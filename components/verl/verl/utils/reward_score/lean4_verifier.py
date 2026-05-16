#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lean4 Verifier - Pure verification logic without side effects

This module provides a clean Lean4 verification interface that:
- Extracts Lean code from model responses
- Sends verification requests to Lean4 server
- Returns structured results without managing any global state

Usage:
    verifier = Lean4Verifier(server_port=8002)
    result = verifier.verify(response, formal_statement)
    # result = {
    #     'success': bool,
    #     'score': float,
    #     'extracted_code': str,
    #     'error_messages': str,
    #     'extraction_method': str
    # }
"""

import re
import time
import logging
import hashlib
from typing import Dict, Optional, Tuple, List, Union
import requests
import os
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from concurrent.futures import ThreadPoolExecutor, as_completed
import asyncio
import aiohttp

from verl.utils.reward_score.format_checker import FormatChecker

# Configure logging
logger = logging.getLogger(__name__)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("requests").setLevel(logging.WARNING)


class Lean4Verifier:
    """
    Pure Lean4 verification without side effects.
    
    This class is designed to be stateless and thread-safe.
    All verification parameters are instance variables, no global state.
    """
    
    def __init__(
        self,
        server_port = 8002,  # Can be int or list of ints
        server_host: str = "localhost",  # Server hostname or IP
        request_timeout: int = 180,
        batch_timeout_buffer: int = 120, # Buffer for batch processing (added to request_timeout)
        require_real_proof: bool = True,
        reconstruct_proof: bool = True,
        max_workers: int = 256,  # Increased default: support high concurrency for Ray Actor mode
        max_retries: int = 1,
        workers_per_server: int = None,
        use_async: bool = False,
        verbose: bool = True,
        enable_format_reward: bool = False,
        format_correct_score: float = 0.2,
        lean4_success_score: float = 0.8,
        format_reward_method: str = "strict",
        # Injection options
        max_heartbeats: Optional[int] = None,
        
        # NOTE: cache_max_entries is kept for backward compatibility, but post-verification
        # caching has been removed to avoid memory overhead. Use in-flight de-dup instead.
        cache_max_entries: int = 0
    ):
        """
        Initialize Lean4 verifier with support for multiple servers.
        
        Args:
            server_port: Port number(s) for Lean4 verification server(s).
                        Can be a single int (8002) or list of ints ([8002, 8003, 8004])
            server_host: Server hostname or IP address (default: "localhost")
                        Can be remote server IP (e.g., "192.168.1.100") to bypass local CPU limits
                        Supports multiple hosts as comma-separated string (e.g., "192.168.1.100,192.168.1.101")
            request_timeout: Timeout for verification requests in seconds
            require_real_proof: If True, proofs with 'sorry' are considered failures
            reconstruct_proof: If True, use proof reconstruction mode
            max_workers: Maximum number of concurrent task submissions (DEPRECATED in async mode).
                        In async mode: use workers_per_server instead
                        In threaded mode: controls ThreadPoolExecutor size
            max_retries: Maximum number of retry attempts (1 = no retry)
            workers_per_server: Number of concurrent requests per server (REPL capacity).
                        Default: max_workers / num_servers
                        Example: 8 servers × 64 REPLs = set workers_per_server=64
            enable_format_reward: If True, use format+lean4 dual scoring system.
                NOTE: format reward only applies when Lean4 succeeds.
            format_correct_score: Score for correct format (default: 0.2)
            lean4_success_score: Score for successful Lean4 compilation (default: 0.8)
            format_reward_method: 'strict' (all-or-nothing) or 'incremental' (partial scoring)
            max_heartbeats: If set (e.g. 0 for unlimited), inject 'set_option maxHeartbeats N' into code.
        
        Scoring System:
            Traditional Mode (enable_format_reward=False):
                - Lean4 success: 1.0
                - Lean4 failure: 0.0
            
            Format Reward Mode (enable_format_reward=True):
                - Format reward is granted ONLY when Lean4 succeeds.
                - Format correct + Lean4 success: 0.2 + 0.8 = 1.0
                - Format correct + Lean4 failure: 0.0 + 0.0 = 0.0
                - Format incorrect + Lean4 success: 0.0 + 0.8 = 0.8
                - Format incorrect + Lean4 failure: 0.0 + 0.0 = 0.0
        
        Examples:
            verifier = Lean4Verifier(server_port=8002)
            
            verifier = Lean4Verifier(
                enable_format_reward=True,
                format_correct_score=0.2,  # Format correct: 0.2
                lean4_success_score=0.8    # Lean4 passed: 0.8
            )
            
            verifier = Lean4Verifier(
                server_host="192.168.1.100,192.168.1.101",
                server_port=8002,
                workers_per_server=64,
                enable_format_reward=True
            )
        """
        # Initialization message (simplified)
        # Full details will be shown in final summary
        
        # Parse server hosts (support comma-separated hosts)
        if isinstance(server_host, str):
            if ',' in server_host:
                self.server_hosts = [h.strip() for h in server_host.split(',')]
            else:
                self.server_hosts = [server_host.strip()]
        elif isinstance(server_host, (list, tuple)):
            self.server_hosts = list(server_host)
        elif hasattr(server_host, '__iter__') and not isinstance(server_host, str):
            # Handle OmegaConf ListConfig and other iterable types
            try:
                self.server_hosts = list(server_host)
            except Exception as e:
                self.server_hosts = ["localhost"]
                logger.warning(f"Failed to convert iterable server_host: {e}")
        else:
            self.server_hosts = ["localhost"]
            logger.warning(f"Unknown server_host type: {type(server_host)}, using localhost")
        
        # Support both single port and multiple ports
        if isinstance(server_port, int):
            self.server_ports = [server_port]
        elif isinstance(server_port, (list, tuple)):
            self.server_ports = list(server_port)
        elif hasattr(server_port, '__iter__') and not isinstance(server_port, str):
            # Handle OmegaConf ListConfig and other iterable types
            try:
                self.server_ports = list(server_port)
            except Exception as e:
                self.server_ports = [8002]
                logger.warning(f"Failed to convert iterable server_port: {e}")
        elif isinstance(server_port, str):
            # Handle string representation of list
            try:
                import ast
                parsed = ast.literal_eval(server_port)
                if isinstance(parsed, list):
                    self.server_ports = parsed
                else:
                    self.server_ports = [8002]
                    logger.warning(f"Parsed server_port is not a list")
            except Exception as e:
                self.server_ports = [8002]
                logger.warning(f"Failed to parse server_port string: {e}")
        else:
            self.server_ports = [8002]  # Default fallback
            logger.warning(f"Unknown server_port type: {type(server_port)}")
        
        self.request_timeout = request_timeout
        self.batch_timeout_buffer = batch_timeout_buffer
        self.require_real_proof = require_real_proof
        self.reconstruct_proof = reconstruct_proof
        self.max_workers = max_workers
        self.max_retries = max_retries
        self.use_async = use_async
        self.verbose = verbose

        # --- server health / cooldown ---
        self._server_cooldown_until: Dict[str, float] = {}
        for url in getattr(self, "server_urls", []):
            self._server_cooldown_until[url] = 0.0
        
        self.enable_format_reward = enable_format_reward
        self.format_correct_score = format_correct_score
        self.lean4_success_score = lean4_success_score
        self.format_reward_method = format_reward_method
        
        self.max_heartbeats = max_heartbeats
        
        if not enable_format_reward:
            self.success_score = 1.0
            self.failure_score = 0.0
            self.format_checker = None
        else:
            self.success_score = format_correct_score + lean4_success_score  # 1.0
            self.failure_score = 0.0
            self.format_checker = FormatChecker(
                format_correct_score=format_correct_score,
                format_incorrect_score=0.0,
                method=format_reward_method
            )
        
        # Keep the explicit value (if any). We'll finalize workers_per_server after
        # we have built `self.server_urls` (because num_servers = len(server_urls),
        # not len(server_ports)).
        self._workers_per_server_explicit = workers_per_server
        
        # Build URLs from host:port combinations
        # If single host, use it for all ports
        # If multiple hosts, match with ports or cycle through
        self.server_urls = []
        if len(self.server_hosts) == 1:
            # Single host: use for all ports
            host = self.server_hosts[0]
            self.server_urls = [f"http://{host}:{port}/api/check" for port in self.server_ports]
        elif len(self.server_hosts) == len(self.server_ports):
            # Equal number: match host[i] with port[i]
            self.server_urls = [f"http://{host}:{port}/api/check" 
                               for host, port in zip(self.server_hosts, self.server_ports)]
        else:
            # Unequal: create all combinations
            for host in self.server_hosts:
                for port in self.server_ports:
                    self.server_urls.append(f"http://{host}:{port}/api/check")
        
        self.current_server_idx = 0

        # --- per-server concurrency (REPL capacity / client-side throttling) ---
        # IMPORTANT: num_servers must match the actual number of server URLs.
        num_servers = len(self.server_urls) if len(self.server_urls) > 0 else 1
        if self._workers_per_server_explicit is None:
            # If not specified, evenly split total max_workers across servers.
            self.workers_per_server = max(1, max_workers // num_servers)
        else:
            self.workers_per_server = int(self._workers_per_server_explicit)

        # Post-verification cache removed (memory-heavy, not effective under high concurrency).
        # We rely on in-flight de-dup within a batch.
        self.cache_max_entries = 0
        
        # Create optimized HTTP session (synchronous for legacy verify method)
        self.session = requests.Session()
        adapter = HTTPAdapter(
            pool_connections=max_workers * len(self.server_urls),
            pool_maxsize=max_workers * len(self.server_urls),
            max_retries=Retry(total=0)
        )
        self.session.mount('http://', adapter)
        
        # Note: We cannot persist session/connector across asyncio.run() calls because each call creates a new event loop.
        # However, session creation overhead is small, and TCP connections can be reused at OS level via keepalive.
        # REPL instance reuse is handled by the server via "reuse": True parameter, independent of client session.
        
        
        logger.info(f"Using HTTP mode with {len(self.server_urls)} server(s): {self.server_urls}")
        logger.info(f"  - Max workers: {max_workers}")
        logger.info(f"  - Max retries: {max_retries}")
        logger.info(f"  - Require real proof: {require_real_proof}")
        logger.info(f"  - Reconstruct proof: {reconstruct_proof}")
        
        # Simplified configuration summary
        # Show first server if only one, otherwise show count
        if len(self.server_urls) == 1:
            servers_info = self.server_urls[0].replace("http://", "").replace("/api/check", "")
        else:
            servers_info = f"{len(self.server_urls)} servers ({self.server_hosts[0]}...)"
        print(f"[Lean4Verifier] Mode: HTTP | Servers: {servers_info} | Workers: {self.max_workers} | Timeout: {self.request_timeout}s")
    
    async def close(self):
        """Close resources (if any persistent resources exist).
        
        Note: Sessions and connectors are created per batch verification and automatically closed.
        This method is provided for cleanup of any future persistent resources.
        """
        # Currently no persistent async resources to clean up
        # Each batch verification creates and closes its own session/connector
        pass
    
    def _get_next_server_url(self) -> str:
        """Get next server URL using round-robin load balancing (HTTP mode only)."""
        if not self.server_urls:
            raise RuntimeError("No Lean4 server URLs configured")

        now = time.time()
        n = len(self.server_urls)
        # Try up to n servers to find one not in cooldown
        for _ in range(n):
            url = self.server_urls[self.current_server_idx]
            self.current_server_idx = (self.current_server_idx + 1) % n
            cooldown_until = self._server_cooldown_until.get(url, 0.0)
            if cooldown_until <= now:
                return url

        # All servers are in cooldown: fall back to the next one anyway
        url = self.server_urls[self.current_server_idx]
        self.current_server_idx = (self.current_server_idx + 1) % n
        return url

    def _cache_key(self, formal_statement: str, extracted_code: str) -> str:
        h = hashlib.sha1()
        h.update((formal_statement or "").encode("utf-8", errors="ignore"))
        h.update(b"\n")
        h.update((extracted_code or "").encode("utf-8", errors="ignore"))
        return h.hexdigest()
    
    def extract_lean_code(
        self, 
        response_text: str, 
        formal_statement: str
    ) -> Tuple[Optional[str], str]:
        """
        Extract and clean Lean 4 code from model response.
        
        Args:
            response_text: The model's response text
            formal_statement: The formal theorem statement (e.g., "theorem example : n + 0 = n := by sorry")
        
        Returns:
            Tuple of (extracted_code, extraction_method)
        """
        code, extraction_method = self._extract_raw_code(response_text)
        
        if code is None:
            return None, extraction_method

        if self.reconstruct_proof:
            final_code = self._reconstruct_proof(code, formal_statement, response_text)
            if final_code is None:
                return None, "reconstruction_failed_no_statement_definition"
            return final_code, "reconstructed_proof"
        else:
            clean_code = "\n".join([line for line in code.split('\n') if not line.strip().startswith('--')])
            clean_code = clean_code.strip()
            final_code = f"import Mathlib\n\n{clean_code}" if not clean_code.strip().startswith("import") else clean_code
            return self._inject_heartbeats(final_code), extraction_method
    
    @staticmethod
    def _extract_raw_code(response_text: str) -> Tuple[Optional[str], str]:
        """Extract the raw Lean code block using the same policy as lean_proof_v2.py."""
        code, extraction_method = None, "no_code_extracted"

        titled_patterns = [
            (r"### (?:Formal Proof|Complete Lean 4 Proof|Lean 4 Code)\s*```(lean4|lean)\n(.*?)\n```", "titled_lean_block"),
            (r"</think>\s*```(lean4|lean)\n(.*?)\n```", "think_block"),
        ]
        for pattern, method in titled_patterns:
            match = re.search(pattern, response_text, re.DOTALL | re.IGNORECASE)
            if match:
                code = match.groups()[-1].strip()
                extraction_method = method
                break

        if code is None:
            all_lean_blocks = re.findall(
                r"```(lean4|lean)\n(.*?)\n```", response_text, re.DOTALL | re.IGNORECASE
            )
            if all_lean_blocks:
                code = all_lean_blocks[-1][-1].strip()
                extraction_method = "generic_lean_block_last"

        if code is None:
            all_thm_blocks = re.findall(
                r"```\n(.*?theorem.*?)```", response_text, re.DOTALL
            )
            if all_thm_blocks:
                code = all_thm_blocks[-1].strip()
                extraction_method = "generic_theorem_block_last"

        if code is None:
            match = re.search(r"^(import Mathlib.*?|(?:theorem|lemma)\s+\w.*)", response_text, re.DOTALL | re.MULTILINE)
            if match:
                code = match.group(1).strip()
                extraction_method = "raw_code_from_keyword"
            else:
                return None, "no_lean_code_found"

        return code, extraction_method

    def _extract_raw_code_for_trivial_check(self, response_text: str) -> Tuple[Optional[str], str]:
        """
        Extract raw model code before reconstruction for trivial-solution detection.
        """
        return self._extract_raw_code(response_text)

    def _inject_heartbeats(self, code: str) -> str:
        """Inject set_option maxHeartbeats if configured."""
        if self.max_heartbeats is None:
            return code
            
        option_str = f"set_option maxHeartbeats {self.max_heartbeats}\n"
        
        # Check for imports
        import_match = re.search(r"^(import\s+.*(?:\n\s*import\s+.*)*)", code, re.MULTILINE)
        
        if import_match:
            last_import_end = import_match.end()
            return code[:last_import_end] + "\n\n" + option_str + code[last_import_end:].lstrip()
        else:
            return option_str + code

    @staticmethod
    def _replace_sorry_in_header(statement_header: str, response_text: str, extracted_code: str) -> str:
        """
        Replace sorry placeholders in abbrev/def definitions in the statement header
        with actual values found in the model response or extracted code.
        """
        if 'sorry' not in statement_header:
            return statement_header

        all_code_blocks = re.findall(r'```(?:lean4?|)\s*\n(.*?)```', response_text, re.DOTALL)
        search_sources = all_code_blocks + ([extracted_code] if extracted_code else [])
        if not search_sources:
            search_sources = [response_text]

        lines = statement_header.split('\n')
        new_lines = []

        for line in lines:
            sorry_match = re.match(
                r"^(\s*(?:noncomputable\s+)?(?:abbrev|def)\s+(\w[\w']*).*?):=\s*(?:by\s+)?sorry\s*$",
                line
            )

            if sorry_match:
                prefix = sorry_match.group(1).rstrip()
                name = sorry_match.group(2)

                replacement_value = None
                for source in search_sources:
                    for m in re.finditer(
                        rf'(?:noncomputable\s+)?(?:abbrev|def)\s+{re.escape(name)}[^\n]*?:=\s*(.+)',
                        source
                    ):
                        val_start = m.group(1).strip()
                        if not val_start or val_start == 'sorry' or val_start.startswith('by sorry'):
                            continue
                        if 'sorry' in val_start.split('\n')[0]:
                            continue
                        after_match = source[m.end():]
                        end_match = re.search(
                            r'\n\s*(?:theorem|lemma|abbrev|def|noncomputable\s+(?:abbrev|def)'
                            r'|section|namespace|open\s|set_option|#|/-)',
                            after_match
                        )
                        if end_match:
                            full_value = val_start + after_match[:end_match.start()]
                        else:
                            full_value = val_start + after_match

                        full_value = full_value.rstrip()
                        if full_value and 'sorry' not in full_value:
                            replacement_value = full_value
                            break
                    if replacement_value:
                        break

                if replacement_value:
                    new_lines.append(f"{prefix} := {replacement_value}")
                else:
                    new_lines.append(line)
            else:
                new_lines.append(line)

        return '\n'.join(new_lines)

    def _reconstruct_proof(self, code: str, formal_statement: str, response_text: str) -> Optional[str]:
        """Reconstruct proof using the same robust policy as lean_proof_v2.py."""
        if not formal_statement or ':=' not in formal_statement:
            return None

        statement_header = formal_statement.rsplit(':=', 1)[0].strip()

        if 'sorry' in statement_header:
            statement_header = self._replace_sorry_in_header(statement_header, response_text, code)

        proof_body = None
        thm_code_start = 0

        thm_name_match = re.search(r"(?:theorem|lemma)\s+([\w][\w'\.]*)", formal_statement)
        if thm_name_match:
            thm_name = thm_name_match.group(1)
            for keyword in ['theorem', 'lemma']:
                pattern = re.compile(
                    rf'(?m)^[ \t]*{re.escape(keyword)}\s+{re.escape(thm_name)}\b'
                )
                matches = list(pattern.finditer(code))
                if matches:
                    thm_pos = matches[-1].start()
                    thm_code_start = thm_pos
                    after_thm = code[thm_pos:]
                    assign_match = re.search(r':=\s*(.*)', after_thm, re.DOTALL)
                    if assign_match:
                        proof_body = assign_match.group(1).strip()
                    break

        if proof_body is None:
            all_thm_matches = list(re.finditer(
                r'(?:theorem|lemma|example)\s+[\w\'\.]*.*?:=\s*(by\b.*|⟨.*|\{.*)',
                code, re.DOTALL
            ))
            if all_thm_matches:
                thm_code_start = all_thm_matches[-1].start()
                proof_body = all_thm_matches[-1].group(1).strip()

        if proof_body is None:
            proof_body = code

        blocked_set_options = re.compile(
            r'^set_option\s+(maxHeartbeats|maxRecDepth)\b', re.IGNORECASE
        )
        set_option_pattern = re.compile(r'^(set_option\s+\S+.*)', re.MULTILINE)
        code_preamble_region = code[:thm_code_start]
        extra_set_options = [
            m.group(0).strip()
            for m in set_option_pattern.finditer(code_preamble_region)
            if not m.group(0).strip().startswith('--')
            and not blocked_set_options.match(m.group(0).strip())
        ]

        proof_body_no_comments = "\n".join([line for line in proof_body.split('\n') if not line.strip().startswith('--')])

        if "import Mathlib" in statement_header:
            base_code = f"{statement_header} := \n{proof_body_no_comments.strip()}"
        else:
            base_code = f"import Mathlib\n\n{statement_header} := \n{proof_body_no_comments.strip()}"

        if extra_set_options:
            lines = base_code.split('\n')
            last_import_idx = max(
                (i for i, line in enumerate(lines) if line.strip().startswith('import ')),
                default=-1
            )
            insert_at = last_import_idx + 1
            lines[insert_at:insert_at] = extra_set_options
            final_code = '\n'.join(lines)
        else:
            final_code = base_code

        if not re.search(r'\b(theorem|lemma|example)\s', final_code):
            return None

        return self._inject_heartbeats(final_code)

    def _infer_error_type_from_result(self, result: Dict) -> str:
        """
        Infer the error_type from a Lean4 server response.
        
        The HTTP endpoint always returns 200 even for per-snippet errors.
        We need to inspect nested fields to identify timeouts and server issues.
        
        Returns:
            - 'timeout': Lean4 verification timeout (proof too complex) - VALID for training
            - 'verification_error': Lean4 verification errors - VALID for training
            - 'server_error': Server/network errors - INVALID for training
            - 'none': Success or no error detected
        """
        if not isinstance(result, dict):
            return "server_error"

        existing_error_type = result.get("error_type")
        if isinstance(existing_error_type, str) and existing_error_type:
            # Check if this is a "queue_full" error (we treat it as server_error for retry, or as invalid sample)
            if existing_error_type == "queue_full":
                return "server_error"
            return existing_error_type

        error_strings: List[str] = []

        top_error = result.get("error")
        if isinstance(top_error, str):
            error_strings.append(top_error)

        results = result.get("results")
        if isinstance(results, list) and results:
            first = results[0]
            if isinstance(first, dict):
                nested_error_type = first.get("error_type")
                if isinstance(nested_error_type, str) and nested_error_type:
                    return nested_error_type
                nested_error = first.get("error")
                if isinstance(nested_error, str):
                    error_strings.append(nested_error)

                response = first.get("response")
                if isinstance(response, dict):
                    messages = response.get("messages", [])
                    if isinstance(messages, list):
                        for msg in messages:
                            if not isinstance(msg, dict):
                                continue
                            data_field = msg.get("data")
                            if isinstance(data_field, dict):
                                msg_error_type = data_field.get("error_type")
                                if isinstance(msg_error_type, str) and msg_error_type:
                                    error_strings.append(msg_error_type)
                            elif isinstance(data_field, str):
                                error_strings.append(data_field)

        for text in error_strings:
            if isinstance(text, str) and "timeout" in text.lower():
                return "timeout"

        if error_strings:
            for text in error_strings:
                if isinstance(text, str):
                    text_lower = text.lower()
                    
                    if "queue full" in text_lower or "server busy" in text_lower:
                        return "server_error" # Treat as server error to trigger invalidation/retry

                    if any(keyword in text_lower for keyword in [
                        'connection', 'network', 'http error', 'server error',
                        'internal server error', '500', '502', '503', '504',
                        'connection refused', 'connection reset'
                    ]):
                        return "server_error"
            
            # Everything else is a Lean4 verification error (linarith failed, type mismatch, etc.).
            return "verification_error"  # Lean4 verification error -> valid=True

        return "none"

    async def send_verification_request_async_with_url(
        self, 
        data_id: str, 
        code: str, 
        session: aiohttp.ClientSession,
        server_url: str
    ) -> Dict:
        """
        """
        payload = {
            "snippets": [{"id": data_id, "code": code}],
            "timeout": self.request_timeout,
            "debug": True,
            "reuse": True
        }
        
        last_timeout_result = None
        network_error_attempts = 0
        
        while True:
            start_time = time.time()
            try:
                timeout = aiohttp.ClientTimeout(
                    total=self.request_timeout + 30,
                    connect=30,
                    sock_read=self.request_timeout + 10
                )
                
                async with session.post(server_url, json=payload, timeout=timeout) as response:
                    if response.status == 200:
                        result = await response.json()
                        error_type = self._infer_error_type_from_result(result)
                        
                        if error_type == "server_error" and "queue full" in str(result).lower():
                             if self.verbose:
                                 logger.warning(f"ID {data_id}: Lean4 Server Queue Full (Logic). Waiting 5s...")
                             await asyncio.sleep(5)
                             continue

                        result['error_type'] = error_type
                        return result
                    
                    if response.status == 503 or response.status == 429:
                        if self.verbose:
                            logger.warning(f"ID {data_id}: Server busy/Queue full ({response.status}). Cooling down server and failing over...")
                        # cooldown current server briefly and try another
                        self._server_cooldown_until[server_url] = time.time() + 5.0
                        if len(self.server_urls) > 1:
                            try:
                                server_url = self._get_next_server_url()
                            except Exception:
                                pass
                        await asyncio.sleep(0.2)
                        continue

                    # 5xx: treat as transient server error and failover to another server
                    if self.verbose:
                        logger.warning(f"ID {data_id}: HTTP error {response.status}")
                    if response.status >= 500 and len(self.server_urls) > 1:
                        # cooldown current server longer and try another
                        self._server_cooldown_until[server_url] = time.time() + 10.0
                        try:
                            alt = self._get_next_server_url()
                            if alt != server_url:
                                if self.verbose:
                                    logger.warning(f"ID {data_id}: Failover from {server_url} -> {alt}")
                                server_url = alt
                        except Exception:
                            pass
                    
                    network_error_attempts += 1
                    if network_error_attempts >= self.max_retries:
                        break
                    await asyncio.sleep(2)
                        
            except asyncio.TimeoutError as e:
                elapsed_time = time.time() - start_time
                if self.verbose:
                    logger.warning(f"ID {data_id}: HTTP timeout after {elapsed_time:.1f}s: {e}")
                # IMPORTANT:
                # Client-side timeouts may include queue-wait / server overload / network jitter.
                # We should NOT count these as Lean4 "timeout" training signal.
                # Only server-reported timeouts (via JSON error_type='timeout' or messages) are treated as 'timeout'.
                last_timeout_result = {
                    "error": f"HTTP timeout (client-side, waited {elapsed_time:.1f}s): {str(e)}",
                    "error_type": "http_timeout"
                }
                
                network_error_attempts += 1
                if network_error_attempts >= self.max_retries:
                    break
                await asyncio.sleep(2)
                    
            except Exception as e:
                if self.verbose:
                    logger.warning(f"ID {data_id}: Request exception {e}")
                network_error_attempts += 1
                if network_error_attempts >= self.max_retries:
                    break
                await asyncio.sleep(2)
        
        if last_timeout_result is not None:
            return last_timeout_result
        return {"error": "Server error or timeout (async mode)", "error_type": "server_error"}
    
    async def send_verification_request_async(self, data_id: str, code: str, session: aiohttp.ClientSession) -> Dict:
        """
        
        Args:
            session: aiohttp client session.
            
        Returns:
        """
        payload = {
            "snippets": [{"id": data_id, "code": code}],
            "timeout": self.request_timeout,
            "debug": True,
            "reuse": True
        }
        
        last_timeout_result = None
        for attempt in range(self.max_retries):
            start_time = time.time()
            try:
                server_url = self._get_next_server_url()
                timeout = aiohttp.ClientTimeout(
                    total=self.request_timeout + 30,  # Total timeout: request_timeout + 30s buffer.
                    connect=30,
                    sock_read=self.request_timeout + 10  # Read timeout: request_timeout + 10s.
                )
                
                async with session.post(server_url, json=payload, timeout=timeout) as response:
                     if response.status == 200:
                        result = await response.json()
                        result['error_type'] = self._infer_error_type_from_result(result)
                        return result
                        
            except asyncio.TimeoutError as e:
                elapsed_time = time.time() - start_time
                logger.warning(f"ID {data_id}: HTTP timeout after {elapsed_time:.1f}s: {e} (attempt {attempt + 1})")
                # Same policy as send_verification_request_async_with_url:
                # Client-side timeouts are NOT Lean4 timeouts.
                last_timeout_result = {
                    "error": f"HTTP timeout (client-side, waited {elapsed_time:.1f}s): {str(e)}",
                    "error_type": "http_timeout"
                }
                
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(2)
                    
            except Exception as e:
                logger.warning(f"ID {data_id}: Request exception {e} (attempt {attempt + 1})")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(2)
        
        if last_timeout_result is not None:
            return last_timeout_result
        return {"error": "Server error or timeout (async mode)", "error_type": "server_error"}

    def send_verification_request(self, data_id: str, code: str) -> Dict:
        """
        Send proof verification request to Lean4 server.
        
        Send verification request to Lean4 server via HTTP.
        
        Args:
            data_id: Unique identifier for this verification request
            code: Lean4 code to verify
            
        Returns:
            Verification result from server with error_type field
        """
        payload = {
            "snippets": [{"id": data_id, "code": code}],
            "timeout": self.request_timeout,
            "debug": True,
            "reuse": True
        }
        
        last_timeout_result = None
        
        # Infinite retry loop for Queue Full / 503
        # We use a separate counter for actual network errors
        network_error_attempts = 0
        
        while True:
            start_time = time.time()
            try:
                server_url = self._get_next_server_url()
                response = self.session.post(
                    server_url, 
                    json=payload, 
                    timeout=(30, self.request_timeout + 10)
                )
                elapsed_time = time.time() - start_time
                
                if response.status_code == 200:
                    result = response.json()
                    error_type = self._infer_error_type_from_result(result)
                    
                    # Check for logical Queue Full (embedded in 200 OK)
                    if error_type == "server_error" and "queue full" in str(result).lower():
                         if self.verbose:
                             logger.warning(f"ID {data_id}: Lean4 Server Queue Full (Logic). Waiting 5s...")
                         time.sleep(5)
                         continue # Infinite retry for queue full

                    result['error_type'] = error_type
                    return result
                
                # Handle 503 Service Unavailable (Queue Full) and 429 Too Many Requests
                if response.status_code == 503 or response.status_code == 429:
                    if self.verbose:
                        logger.warning(f"ID {data_id}: Server busy/Queue full ({response.status_code}). Waiting 5s...")
                    time.sleep(5) # Fixed backoff for queue full
                    continue # Infinite retry for queue full

                if self.verbose:
                    logger.warning(f"ID {data_id}: HTTP error {response.status_code}")
                
                # For other errors, use limited retries
                network_error_attempts += 1
                if network_error_attempts >= self.max_retries:
                    break
                time.sleep(2)
                
            except requests.exceptions.Timeout as e:
                elapsed_time = time.time() - start_time
                if self.verbose:
                    logger.warning(f"ID {data_id}: HTTP timeout after {elapsed_time:.1f}s: {e}")
                # IMPORTANT:
                # Client-side timeouts may include queue-wait / server overload / network jitter.
                # Do NOT treat them as Lean4 "timeout".
                last_timeout_result = {
                    "error": f"HTTP timeout (client-side, waited {elapsed_time:.1f}s): {str(e)}",
                    "error_type": "http_timeout"
                }
                
                network_error_attempts += 1
                if network_error_attempts >= self.max_retries:
                    break
                time.sleep(2)
                
            except requests.exceptions.RequestException as e:
                if self.verbose:
                    logger.warning(f"ID {data_id}: Request exception {e}")
                network_error_attempts += 1
                if network_error_attempts >= self.max_retries:
                    break
                time.sleep(2)
        
        if last_timeout_result is not None:
            return last_timeout_result
        return {"error": "Server error or timeout (HTTP mode)", "error_type": "server_error"}
    
    # ---------------------------------------------------------------------------
    # Trivial-solution detection for PutnamBench-style abbrev/def problems
    # Keep this logic aligned with components/kimina-lean-server/server/proof/lean_proof_v2.py.
    # ---------------------------------------------------------------------------
    _SUBSTANTIVE_MATH_INDICATORS = [
        'nlinarith', 'linarith', 'omega', 'polyrith', 'positivity',
        'ring_nf', 'field_simp', 'norm_num', 'norm_cast', 'push_cast', 'mod_cast',
        'native_decide',
        'calc ', 'induction ', 'interval_cases',
        'sq_nonneg', 'sq_abs', 'abs_nonneg', 'mul_pos', 'div_pos',
    ]

    _RESTATEMENT_INDICATORS = [
        '∀', '∃',
        '{ ', '{(',
        '| ',
        'Set.',
        'Finset.',
        '∑', '∫',
        'Tendsto',
        'Filter',
        'atTop',
        'Continuous',
        'ContDiff',
        'Differentiable',
        'StrictMono',
        'Polynomial.eval',
        'MvPolynomial.eval',
        'Matrix',
        ' ∧ ', ' ∨ ',
        ' ↔ ',
        'Coprime',
        'IsRelPrime',
        '.Prime',
        'BijOn',
        'IsCancelMul',
        'Semigroup',
        'Nonempty',
        'Countable',
        'Infinite',
        '.Finite',
        'EuclideanSpace',
        'AffineSubspace',
        'Module.finrank',
        'closedBall',
        'sphere',
        'midpoint',
        'Function.Injective',
    ]

    @staticmethod
    def _is_concrete_abbrev_value(abbrev_value: str) -> bool:
        val = abbrev_value.strip()
        if not val:
            return False

        if re.match(r'^-?\s*\d+(\s*/\s*\d+)?$', val):
            return True

        if val in ('True', 'False'):
            return True

        if len(val) < 200:
            if not any(ind in val for ind in Lean4Verifier._RESTATEMENT_INDICATORS):
                return True

        return False

    @staticmethod
    def _has_substantive_math(proof_body: str) -> bool:
        for indicator in Lean4Verifier._SUBSTANTIVE_MATH_INDICATORS:
            if indicator in proof_body:
                return True

        use_matches = re.findall(r'\buse\s+(.+?)(?:\n|$)', proof_body)
        for use_arg in use_matches:
            if re.search(r'\d', use_arg):
                return True

        return False

    @staticmethod
    def is_trivial_abbrev_solution(lean_code: str, proof_code: str) -> bool:
        """
        Detect PutnamBench-style abbrev/def := sorry loopholes.

        This intentionally follows lean_proof_v2.py's allowlist approach:
        concrete answer definitions and proofs with substantive math are not marked trivial.
        """
        if not lean_code or not proof_code:
            return False

        has_abbrev_sorry = bool(re.search(
            r'(?:noncomputable\s+)?(?:abbrev|def)\s+\w[\w\']*[^\n]*?:=\s*(?:by\s+)?sorry',
            lean_code
        ))
        if not has_abbrev_sorry:
            return False

        abbrev_defs = re.findall(
            r'(?:noncomputable\s+)?(?:abbrev|def)\s+(\w[\w\']*)[^\n]*?:=\s*(.+)',
            proof_code
        )
        if not abbrev_defs:
            return False

        replaced_values = []
        for _name, val in abbrev_defs:
            first_line = val.split('\n')[0].strip()
            if 'sorry' not in first_line:
                full_val = val.strip()
                end_match = re.search(
                    r'\n\s*(?:theorem|lemma|abbrev|def|noncomputable\s+(?:abbrev|def)'
                    r'|section|namespace|open\s|set_option|#|/-)',
                    '\n' + full_val
                )
                if end_match:
                    full_val = full_val[:end_match.start()].strip()
                replaced_values.append(full_val)

        if not replaced_values:
            return False

        if all(Lean4Verifier._is_concrete_abbrev_value(v) for v in replaced_values):
            return False

        thm_match = re.search(
            r'\b(?:theorem|lemma)\s+\w[\w\']*.*?:=\s*(.*)',
            proof_code, re.DOTALL
        )
        if not thm_match:
            return False
        proof_body = thm_match.group(1).strip()

        proof_body_clean = re.sub(r'/-.*?-/', '', proof_body, flags=re.DOTALL)
        proof_body_clean = '\n'.join(
            line.split('--')[0] for line in proof_body_clean.split('\n')
        ).strip()

        if not proof_body_clean:
            return False

        if Lean4Verifier._has_substantive_math(proof_body_clean):
            return False

        return True

    def is_proof_successful(self, result: Dict) -> bool:
        """
        Check if a proof verification was successful.
        
        Args:
            result: Verification result from server
            
        Returns:
            True if proof is successful, False otherwise
        """
        if "error" in result or not result.get("results") or "error" in result["results"][0]:
            return False
        
        response = result["results"][0].get("response", {})
        if any(msg.get("severity") == "error" for msg in response.get("messages", [])):
            return False
        
        if self.require_real_proof and self._has_sorry(result):
            return False
        
        return True
    
    def _has_sorry(self, result: Dict) -> bool:
        """Check if the verification result contains 'sorry'."""
        try:
            response = result.get("results", [{}])[0].get("response", {})
            if response.get("sorries"):
                return True
            return any(
                "sorry" in msg.get("data", "").lower()
                for msg in response.get("messages", [])
                if msg.get("severity") == "warning"
            )
        except (IndexError, AttributeError):
            return False
    
    def format_error_messages(self, result: Dict) -> str:
        """
        Extract and format all error and warning messages from verification result.
        
        Args:
            result: Verification result from server
            
        Returns:
            Formatted error messages string
        """
        all_messages = []

        # 1. Check for timeout errors first
        error_type = result.get('error_type', 'none')
        if error_type == 'timeout':
            return "The proof took too long to verify (Lean4 verification timeout - exceeded the time limit)."
        if error_type == 'http_timeout':
            return "HTTP request timeout (network or server issue - not a verification timeout)."

        # 2. Client or top-level errors
        if "error" in result:
            all_messages.append(f"Client error: {result['error']}")
            return "\n\n".join(all_messages)

        res0 = result.get("results", [{}])[0]

        # 3. Server-level errors
        if "error" in res0:
            all_messages.append(f"Server error: {res0['error']}")

        response = res0.get("response", {})
        if not response:
            return "\n\n".join(all_messages) if all_messages else "Unknown error without response"

        # 4. Extract errors and "sorry" warnings from Lean messages
        error_details, sorry_warnings = [], []
        for msg in response.get("messages", []):
            pos_info = ""
            if "pos" in msg and "endPos" in msg:
                start, end = msg["pos"], msg["endPos"]
                pos_info = f" (Line {start.get('line', '?')}:{start.get('column', '?')} to {end.get('line', '?')}:{end.get('column', '?')})"
            
            formatted_msg = f"{msg.get('data', '')}{pos_info}"
            
            if msg.get("severity") == "error":
                error_details.append(formatted_msg)
            elif "sorry" in msg.get("data", "").lower():
                sorry_warnings.append(formatted_msg)

        if error_details:
            all_messages.append("Lean errors:\n" + "\n".join(error_details))
        if sorry_warnings:
            all_messages.append("Sorry warnings:\n" + "\n".join(sorry_warnings))

        # 5. Extract detailed "sorries" information
        sorries_details = []
        for i, sorry in enumerate(response.get("sorries", []), 1):
            pos_info = ""
            if "pos" in sorry and "endPos" in sorry:
                pos_info = f" (Line {sorry['pos'].get('line', '?')}, Col {sorry['pos'].get('column', '?')})"
            
            goal = sorry.get("goal", "No goal information")
            sorries_details.append(f"Sorry #{i}{pos_info}:\nGoal: {goal}")

        if sorries_details:
            all_messages.append("Sorry details:\n" + "\n\n".join(sorries_details))
            
        return "\n\n".join(all_messages) if all_messages else "Unknown error"
    
    def verify(
        self, 
        response: str, 
        formal_statement: str,
        sample_id: Optional[str] = None
    ) -> Dict:
        """
        Verify a single response and return structured result.
        
        This is the main interface for single verification.
        
        Args:
            response: Model-generated response containing the proof
            formal_statement: The formal theorem statement
            sample_id: Optional unique identifier for logging
            
        Returns:
            Dictionary containing:
                - success: Boolean indicating success
                - score: The reward score (float)
                - extracted_code: The extracted Lean code (str)
                - error_messages: Formatted error messages (str, empty if success)
                - extraction_method: Method used for code extraction (str)
                - error_type: Type of error ('none', 'verification_error', 'server_error', 'extraction_error')
        """
        result = {
            "success": False,
            "score": self.failure_score,
            "extracted_code": "",
            "error_messages": "",
            "extraction_method": "",
            "error_type": "unknown",
        }
        
        data_id = sample_id if sample_id else f"verify_{int(time.time() * 1000000)}"
        
        try:
            # Extract Lean code
            extracted_code, extraction_method = self.extract_lean_code(response, formal_statement)
            result["extraction_method"] = extraction_method
            
            if not extracted_code:
                result["error_messages"] = f"Failed to extract Lean code: {extraction_method}"
                result["error_type"] = "extraction_error"
                return result
            
            result["extracted_code"] = extracted_code
            
            # Send verification request
            verify_result = self.send_verification_request(data_id, extracted_code)
            
            # Check error type from server response
            error_type = verify_result.get('error_type', 'unknown')
            result["error_type"] = error_type

            # keep only error_type (timeout is server-side lean timeout)
            
            # Check if proof is successful
            is_success = self.is_proof_successful(verify_result)

            # --- Trivial-solution detection (kept in sync with lean_proof_v2.py) ---
            is_trivial = False
            if is_success and formal_statement and response:
                raw_code, _ = self._extract_raw_code_for_trivial_check(response)
                if raw_code:
                    is_trivial = self.is_trivial_abbrev_solution(formal_statement, raw_code)
                    if is_trivial:
                        is_success = False
                        result["is_trivial_solution"] = True

            result["success"] = is_success
            
            if self.enable_format_reward:
                if is_success:
                    format_result = self.format_checker.check_format(response, extracted_code)
                    result["format_correct"] = format_result['format_correct']
                    result["format_score"] = format_result['format_score']
                    result["missing_sections"] = format_result['missing_sections']
                else:
                    result["format_correct"] = 0
                    result["format_score"] = 0.0
                    result["missing_sections"] = 0
                
                lean4_score = self.lean4_success_score if is_success else 0.0
                result["lean4_score"] = lean4_score
                
                result["score"] = result["format_score"] + lean4_score
            else:
                result["score"] = self.success_score if is_success else self.failure_score
                result["format_correct"] = None
                result["format_score"] = None
                result["lean4_score"] = result["score"]
            
            # If failed, extract detailed error messages
            if not is_success:
                if is_trivial:
                    result["error_messages"] = (
                        "Trivial solution detected: the model defined abbrev/def by copying "
                        "the theorem condition, then proved with a trivial unfold tactic."
                    )
                    result["error_type"] = "trivial_solution"
                else:
                    result["error_messages"] = self.format_error_messages(verify_result)
                    # Keep timeout as separate type; only mark as verification_error if no specific type
                    if error_type == 'none':
                        result["error_type"] = "verification_error"
                    # Otherwise keep the error_type from server response (timeout, server_error, etc.)
            else:
                result["error_type"] = "none"
            
            return result
            
        except Exception as e:
            logger.error(f"Error in verification for {data_id}: {e}")
            result["error_messages"] = f"Exception during verification: {str(e)}"
            result["error_type"] = "exception"
            return result
    
    async def verify_async_with_url(
        self, 
        response: str, 
        formal_statement: str,
        sample_id: Optional[str],
        session: aiohttp.ClientSession,
        server_url: str,
        inflight_dedup: Optional[Dict[str, "asyncio.Future"]] = None
    ) -> Dict:
        """
        
        Args:
            session: aiohttp session.
            
        Returns:
        """
        result = {
            "success": False,
            "score": self.failure_score,
            "extracted_code": "",
            "error_messages": "",
            "extraction_method": "",
            "error_type": "unknown",
        }
        
        data_id = sample_id if sample_id else f"verify_{int(time.time() * 1000000)}"
        
        try:
            # Extract Lean code
            extracted_code, extraction_method = self.extract_lean_code(response, formal_statement)
            result["extraction_method"] = extraction_method
            
            if not extracted_code:
                result["error_messages"] = f"Failed to extract Lean code: {extraction_method}"
                result["error_type"] = "extraction_error"
                return result
            
            result["extracted_code"] = extracted_code

            # --- key for in-flight de-dup ---
            cache_key = self._cache_key(formal_statement, extracted_code)

            # In-flight de-dup (within the same batch/event-loop):
            # If multiple samples produce identical (formal_statement, extracted_code),
            # send only ONE request and share the verify_result.
            if inflight_dedup is not None and cache_key in inflight_dedup:
                verify_result = await inflight_dedup[cache_key]
            else:
                fut: Optional["asyncio.Future"] = None
                if inflight_dedup is not None:
                    fut = asyncio.get_running_loop().create_future()
                    inflight_dedup[cache_key] = fut
                try:
                    # Send verification request to specified server
                    verify_result = await self.send_verification_request_async_with_url(
                        data_id, extracted_code, session, server_url
                    )
                    if fut is not None and not fut.done():
                        fut.set_result(verify_result)
                except Exception as e:
                    verify_result = {"error": f"verify_async_with_url exception: {e}", "error_type": "exception"}
                    if fut is not None and not fut.done():
                        fut.set_result(verify_result)
                finally:
                    if inflight_dedup is not None:
                        inflight_dedup.pop(cache_key, None)
            
            # Check error type from server response
            error_type = verify_result.get('error_type', 'unknown')
            result["error_type"] = error_type

            # Check if proof is successful
            is_success = self.is_proof_successful(verify_result)

            # --- Trivial-solution detection (kept in sync with lean_proof_v2.py) ---
            is_trivial = False
            if is_success and formal_statement and response:
                raw_code, _ = self._extract_raw_code_for_trivial_check(response)
                if raw_code:
                    is_trivial = self.is_trivial_abbrev_solution(formal_statement, raw_code)
                    if is_trivial:
                        is_success = False
                        result["is_trivial_solution"] = True

            result["success"] = is_success
            
            if self.enable_format_reward:
                if is_success:
                    format_result = self.format_checker.check_format(response, extracted_code)
                    result["format_correct"] = format_result['format_correct']
                    result["format_score"] = format_result['format_score']
                    result["missing_sections"] = format_result['missing_sections']
                else:
                    result["format_correct"] = 0
                    result["format_score"] = 0.0
                    result["missing_sections"] = 0
                
                lean4_score = self.lean4_success_score if is_success else 0.0
                result["lean4_score"] = lean4_score
                
                result["score"] = result["format_score"] + lean4_score
            else:
                result["score"] = self.success_score if is_success else self.failure_score
                result["format_correct"] = None
                result["format_score"] = None
                result["lean4_score"] = result["score"]
            
            # If failed, extract detailed error messages
            if not is_success:
                if is_trivial:
                    result["error_messages"] = (
                        "Trivial solution detected: the model defined abbrev/def by copying "
                        "the theorem condition, then proved with a trivial unfold tactic."
                    )
                    result["error_type"] = "trivial_solution"
                else:
                    result["error_messages"] = self.format_error_messages(verify_result)
                    if error_type == 'none':
                        result["error_type"] = "verification_error"
            else:
                result["error_type"] = "none"
                
        except Exception as e:
            logger.error(f"Exception in verify_async_with_url for {data_id}: {e}")
            result["error_messages"] = f"Verification exception: {str(e)}"
            result["error_type"] = "exception"
        
        return result
    
    async def verify_async(
        self, 
        response: str, 
        formal_statement: str,
        sample_id: Optional[str] = None,
        session: Optional[aiohttp.ClientSession] = None
    ) -> Dict:
        """
        
        Args:
            
        Returns:
        """
        result = {
            "success": False,
            "score": self.failure_score,
            "extracted_code": "",
            "error_messages": "",
            "extraction_method": "",
            "error_type": "unknown"
        }
        
        data_id = sample_id if sample_id else f"verify_{int(time.time() * 1000000)}"
        
        try:
            # Extract Lean code
            extracted_code, extraction_method = self.extract_lean_code(response, formal_statement)
            result["extraction_method"] = extraction_method
            
            if not extracted_code:
                result["error_messages"] = f"Failed to extract Lean code: {extraction_method}"
                result["error_type"] = "extraction_error"
                return result
            
            result["extracted_code"] = extracted_code
            
            # Send verification request
            close_session = False
            if session is None:
                session = aiohttp.ClientSession()
                close_session = True
            
            try:
                verify_result = await self.send_verification_request_async(data_id, extracted_code, session)
            finally:
                if close_session:
                    await session.close()
            
            # Check error type from server response
            error_type = verify_result.get('error_type', 'unknown')
            result["error_type"] = error_type
            
            # Check if proof is successful
            is_success = self.is_proof_successful(verify_result)

            # --- Trivial-solution detection (kept in sync with lean_proof_v2.py) ---
            is_trivial = False
            if is_success and formal_statement and response:
                raw_code, _ = self._extract_raw_code_for_trivial_check(response)
                if raw_code:
                    is_trivial = self.is_trivial_abbrev_solution(formal_statement, raw_code)
                    if is_trivial:
                        is_success = False
                        result["is_trivial_solution"] = True

            result["success"] = is_success
            
            if self.enable_format_reward:
                if is_success:
                    format_result = self.format_checker.check_format(response, extracted_code)
                    result["format_correct"] = format_result['format_correct']
                    result["format_score"] = format_result['format_score']
                    result["missing_sections"] = format_result['missing_sections']
                else:
                    result["format_correct"] = 0
                    result["format_score"] = 0.0
                    result["missing_sections"] = 0
                
                lean4_score = self.lean4_success_score if is_success else 0.0
                result["lean4_score"] = lean4_score
                
                result["score"] = result["format_score"] + lean4_score
            else:
                result["score"] = self.success_score if is_success else self.failure_score
                result["format_correct"] = None
                result["format_score"] = None
                result["lean4_score"] = result["score"]
            
            # If failed, extract detailed error messages
            if not is_success:
                if is_trivial:
                    result["error_messages"] = (
                        "Trivial solution detected: the model defined abbrev/def by copying "
                        "the theorem condition, then proved with a trivial unfold tactic."
                    )
                    result["error_type"] = "trivial_solution"
                else:
                    result["error_messages"] = self.format_error_messages(verify_result)
                    if error_type == 'none':
                        result["error_type"] = "verification_error"
            else:
                result["error_type"] = "none"
            
            return result
            
        except Exception as e:
            logger.error(f"Error in verification for {data_id}: {e}")
            result["error_messages"] = f"Exception during verification: {str(e)}"
            result["error_type"] = "exception"
            return result
    
    def verify_batch(
        self, 
        responses: List[str], 
        formal_statements: List[str],
        sample_ids: Optional[List[str]] = None,
        use_multithreading: bool = True,
        max_workers_override: Optional[int] = None
    ) -> List[Dict]:
        """
        Verify a batch of responses with optimal parallelism.
        
        For Ray Actor mode: Uses Ray's native async API for maximum throughput.
        For HTTP mode: Uses ThreadPoolExecutor or asyncio for concurrent requests.
        
        Args:
            responses: List of model-generated responses
            formal_statements: List of formal theorem statements
            sample_ids: Optional list of unique identifiers
            use_multithreading: If True, use parallel verification (ThreadPoolExecutor)
            max_workers_override: Optional override for max_workers (e.g., when split across chunks)
            
        Returns:
            List of verification result dictionaries (in original order)
        
        Note:
            use_async mode is controlled by self.use_async (set in __init__)
        """
        if sample_ids is None:
            sample_ids = [f"batch_{i}" for i in range(len(responses))]
        
        if (not use_multithreading and not self.use_async) or len(responses) < 4:
            # Sequential verification for small batches
            return [
                self.verify(resp, formal, sid)
                for resp, formal, sid in zip(responses, formal_statements, sample_ids)
            ]
        
        if self.use_async:
            # verify_batch is called from sync context (ThreadPoolExecutor),
            # so it's safe to use asyncio.run() which creates a new event loop
            # Each asyncio.run() call creates a new event loop, so we must create new session for each batch
            return asyncio.run(self._verify_batch_async(responses, formal_statements, sample_ids, max_workers_override))
        else:
            # Use ThreadPoolExecutor for concurrent HTTP requests
            # Note: Threaded mode doesn't support dynamic override easily without recreating executor, 
            # but we pass it anyway for future extensions.
            return self._verify_batch_threaded(responses, formal_statements, sample_ids)
    
    async def _verify_batch_async(
        self,
        responses: List[str],
        formal_statements: List[str],
        sample_ids: List[str],
        max_workers_override: Optional[int] = None
    ) -> List[Dict]:
        """
        
        Added Hard Timeout: Enforces a strict time limit on the entire batch to prevent infinite retry loops.
        """
        total_samples = len(responses)
        num_servers = len(self.server_urls)
        
        # Determine effective max_workers and workers_per_server
        effective_max_workers = max_workers_override if max_workers_override is not None else self.max_workers
        
        # Calculate local workers per server.
        # - If explicitly configured, honor it.
        # - Otherwise split effective_max_workers across servers.
        if self._workers_per_server_explicit is not None:
            local_workers_per_server = max(1, int(self._workers_per_server_explicit))
        else:
            local_workers_per_server = max(1, effective_max_workers // num_servers) if num_servers > 0 else effective_max_workers
            
        logger.info(f"[Batch Async] Processing {total_samples} samples. Max workers: {effective_max_workers} (Per server: {local_workers_per_server})")
        
        # Dynamic scheduling: All tasks in queue, workers continuously pull until done
        queue = asyncio.Queue()
        for i in range(total_samples):
            queue.put_nowait(i)
        
        # Add sentinel values (None) to signal workers to exit after all tasks processed
        # This allows workers to block-wait for tasks without busy-looping
        num_total_workers = local_workers_per_server * num_servers
        for _ in range(num_total_workers):
            queue.put_nowait(None)  # Sentinel value to signal worker exit
            
        results_dict = {}
        
        # Create connector for this batch verification
        # Note: Each asyncio.run() creates a new event loop, so we must create new connector and session.
        # However, with force_close=False and TCP keepalive, underlying TCP connections may be reused by OS.
        # REPL instance reuse is handled by server via "reuse": True parameter, independent of client session.
        connector = aiohttp.TCPConnector(
            limit=local_workers_per_server * num_servers,
            limit_per_host=local_workers_per_server,
            ttl_dns_cache=300,
            force_close=False  # Keep connections alive - allows OS-level TCP connection reuse via keepalive
        )
        
        async def worker(server_url: str):
            """
            Dynamic worker: continuously processes tasks from queue until all tasks are done.
            This enables true dynamic scheduling:
            - 300 requests, 200 workers: first 200 workers start immediately
            - As workers finish, they immediately pick up remaining tasks from queue
            - No batching or idle workers - optimal utilization
            
            Worker exits when receiving None (sentinel value) indicating all tasks are distributed.
            """
            processed_count = 0
            while True:
                try:
                    # Blocking wait for next task - worker stays alive until sentinel received
                    # This enables dynamic scheduling: idle workers immediately grab next available task
                    idx = await queue.get()
                    
                    # Sentinel value (None) signals worker to exit
                    if idx is None:
                        queue.task_done()
                        logger.debug(f"Worker for {server_url} exiting (processed {processed_count} tasks)")
                        return
                    
                    try:
                        # Process the request
                        resp = responses[idx]
                        formal = formal_statements[idx]
                        sid = sample_ids[idx]
                        
                        # Send verification request
                        result = await self.verify_async_with_url(
                            resp, formal, sid, session, server_url,
                            inflight_dedup=inflight_dedup
                        )
                        results_dict[idx] = result
                        processed_count += 1
                        
                    except Exception as e:
                        logger.error(f"Worker exception for sample {sid if 'sid' in locals() else idx}: {e}")
                        results_dict[idx] = {
                            "success": False,
                            "score": self.failure_score,
                            "extracted_code": "",
                            "error_messages": f"Worker exception: {str(e)}",
                            "extraction_method": "error",
                            "error_type": "exception"
                        }
                        processed_count += 1
                    finally:
                        queue.task_done()
                        if self.verbose and len(results_dict) % 10 == 0:
                                print(f"[LEAN4 ASYNC] Progress: {len(results_dict)}/{total_samples}")
                                
                except asyncio.CancelledError:
                    # Worker cancelled (e.g., timeout) - log and exit
                    logger.debug(f"Worker for {server_url} cancelled (processed {processed_count} tasks)")
                    return
                except Exception as e:
                    # Unexpected error - log and continue (but mark task as done if we got one)
                    logger.error(f"Unexpected worker error for {server_url}: {e}")
                    if 'idx' in locals() and idx is not None:
                        queue.task_done()

        # Hard Deadline: Total batch time limit
        # If individual requests timeout at 120s, the batch shouldn't take much longer than that + buffer
        # We set it to request_timeout + batch_timeout_buffer (configurable)
        # This ensures we maximize valid samples even if the server is slow
        BATCH_TIMEOUT = self.request_timeout + self.batch_timeout_buffer 

        # Create session for this batch verification (must be within current event loop)
        # Session is automatically closed by async with context manager
        async with aiohttp.ClientSession(connector=connector) as session:
            try:
                # In-flight de-dup map for this batch (cache key -> Future[verify_result])
                inflight_dedup: Dict[str, asyncio.Future] = {}

                worker_tasks = []
                for url in self.server_urls:
                    for i in range(local_workers_per_server):
                            # 2025-11-27: Staggered start to prevent server overload
                            delay = i * 0.05
                            worker_tasks.append(asyncio.create_task(self._delayed_worker(worker, url, delay)))
                
                # 3. Wait for all tasks with a HARD DEADLINE
                # This ensures that even if workers are stuck in retry loops, we kill them eventually.
                await asyncio.wait_for(asyncio.gather(*worker_tasks), timeout=BATCH_TIMEOUT)
                    
            except asyncio.TimeoutError:
                logger.error(f"[Batch Async] Batch timed out after {BATCH_TIMEOUT}s! Cancelling remaining tasks.")
                # Any items not in results_dict are failed
                for i in range(total_samples):
                    if i not in results_dict:
                        results_dict[i] = {
                            "success": False,
                            "score": self.failure_score,
                            "extracted_code": "",
                            "error_messages": "Batch hard timeout limit exceeded (killed by client)",
                            "error_type": "batch_timeout"
                        }
            except Exception as e:
                logger.error(f"[Batch Async] Unexpected batch error: {e}")
            # Session is automatically closed by async with context manager
        
        # Ensure we return a result for every input
        final_results = []
        for i in range(total_samples):
            if i in results_dict:
                final_results.append(results_dict[i])
            else:
                final_results.append({
                    "success": False,
                    "score": self.failure_score,
                    "extracted_code": "",
                    "error_messages": "Missing result (unknown error)",
                    "error_type": "unknown"
                })
                
        return final_results

    async def _delayed_worker(self, worker_func, url, delay):
        """Helper to delay worker start."""
        if delay > 0:
            await asyncio.sleep(delay)
        await worker_func(url)



    def _verify_batch_threaded(
        self,
        responses: List[str],
        formal_statements: List[str],
        sample_ids: List[str]
    ) -> List[Dict]:
        """
        Batch verification using ThreadPoolExecutor (for HTTP mode).
        
        Uses chunked processing to ensure we never exceed server REPL capacity.
        """
        results_dict = {}
        
        def verify_single(idx: int, resp: str, formal: str, sid: str):
            """Helper function for thread execution"""
            try:
                result = self.verify(resp, formal, sid)
                return idx, result
            except Exception as e:
                logger.error(f"Error verifying sample {sid}: {e}")
                return idx, {
                    "success": False,
                    "score": self.failure_score,
                    "extracted_code": "",
                    "error_messages": f"Exception during verification: {str(e)}",
                    "extraction_method": "error",
                    "error_type": "exception"
                }
        
        # Streaming processing: submit all tasks at once, ThreadPoolExecutor manages the queue
        # max_workers limits concurrency, excess tasks wait in queue automatically
        # Example: 256 samples with max_workers=135 means:
        #   - First 135 tasks run immediately
        #   - Remaining 121 tasks wait in queue
        #   - As each task completes, the next queued task starts automatically
        total_samples = len(responses)
        num_servers = len(self.server_urls)
        
        avg_per_server = self.max_workers // num_servers if num_servers > 0 else self.max_workers
        print(f"[LEAN4 STREAMING] {num_servers} servers, processing {total_samples} samples with {self.max_workers} max concurrent workers (~{avg_per_server} per server)")
        logger.warning(f"[LEAN4 STREAMING] {num_servers} servers, {total_samples} samples, max_workers={self.max_workers}")
        
        # Streaming: submit all tasks at once, ThreadPoolExecutor handles queuing
        # 2025-11-27 FIX: Do NOT create a new ThreadPoolExecutor inside verify_batch.
        # Re-use a shared ThreadPoolExecutor or create ONE global one if not present.
        # Creating a new executor for every batch call causes thread explosion when
        # multiple batches (chunks) run concurrently.
        
        # However, since `verify_batch` is stateless and we don't have a persistent
        # executor in the class (to avoid lifecycle issues in Ray), we must implement
        # a semaphore-based limiter or rely on the caller to throttle.
        
        # Given the architectural constraint (BatchRewardManager runs multiple chunks),
        # the SAFEST fix is to use the global limiter pattern within this process.
        
        # But wait, we are in `Lean4Verifier` which is instantiated ONCE globally
        # in `compute_score` via `_GLOBAL_VERIFIER`.
        
        # So we SHOULD have a persistent executor in `__init__`.
        # Let's check __init__. It creates `self.session` but not `self.executor`.
        
        # FIX: We will create the executor on the fly but we must ensure we don't
        # explode threads.
        # Actually, the cleaner fix is to add `self.executor` to `__init__` and use it here.
        # But to minimize code changes in this specific patch, let's check if we have one.
        
        if not hasattr(self, 'executor') or self.executor is None:
             # Lazy initialization of a persistent executor
             # This ensures we only have MAX_WORKERS threads TOTAL for this process
             self.executor = ThreadPoolExecutor(max_workers=self.max_workers)
             
        futures = {
            self.executor.submit(verify_single, idx, responses[idx], formal_statements[idx], sample_ids[idx]): idx
            for idx in range(total_samples)
        }
            
        # Process results as they complete (streaming)
        for future in as_completed(futures):
            idx, result = future.result()
            results_dict[idx] = result
        
        # Return results in original order
        return [results_dict[i] for i in range(len(responses))]


# Global cache for the verifier instance to avoid re-initialization overhead
_GLOBAL_VERIFIER = None
# NOTE: Ray clusters may reuse Python worker processes across multiple training runs.
# We must reinitialize the global verifier when critical config changes; otherwise
# settings like max_heartbeats/request_timeout can silently stay at old defaults.
_GLOBAL_VERIFIER_CONFIG = None

# Backward compatibility function
def compute_score(
    solution_str: str = None,
    formal_statement: str = None,
    predict_str: str = None,
    ground_truth: str = None,
    # Batch inputs (for BatchRewardManager)
    solution_strs: List[str] = None,
    ground_truths: List[str] = None,
    # Common args
    server_port: int = 8002,
    server_host = "localhost",
    request_timeout: int = 180,
    batch_timeout_buffer: int = 120,
    require_real_proof: bool = True,
    reconstruct_proof: bool = True,
    success_score: float = 1.0,  # DEPRECATED: kept for backward compatibility
    failure_score: float = 0.0,  # DEPRECATED: kept for backward compatibility
    max_retries: int = 1,
    max_workers: int = 256,
    workers_per_server: int = None,
    use_async: bool = False,
    verbose: bool = False,
    filter_invalid_samples: bool = True,
    enable_format_reward: bool = False,
    format_correct_score: float = 0.2,
    lean4_success_score: float = 0.8,
    format_reward_method: str = "strict",
    cache_max_entries: int = 0,
    max_heartbeats: int = None,
    **kwargs
) -> Union[dict, List[dict]]:
    """
    Backward compatible compute_score function.
    
    This maintains compatibility with existing code that uses the old API.
    
    Args:
        success_score: (DEPRECATED) Ignored, kept for backward compatibility
        failure_score: (DEPRECATED) Ignored, kept for backward compatibility
        enable_format_reward: If True, use format+lean4 dual scoring.
            NOTE: format reward only applies when Lean4 succeeds.
        format_correct_score: Score for correct format (default: 0.2)
        lean4_success_score: Score for Lean4 success (default: 0.8)
        format_reward_method: 'strict' or 'incremental'
        filter_invalid_samples: If True, returns a dict with 'score' and 'valid' flag.
            - valid=True: Lean4 verification result (success or verification error/timeout)
            - valid=False: Server/network/extraction errors (should be filtered)
        max_heartbeats: Inject maxHeartbeats option (e.g. 0)
    
    Returns:
        Dict with 'score' (float) and 'valid' (bool) keys when filter_invalid_samples=True
    """
    global _GLOBAL_VERIFIER, _GLOBAL_VERIFIER_CONFIG

    # Optional: allow callers to explicitly scope the verifier cache to a run/job.
    # This avoids silent stale config when Python workers are reused across runs.
    # You can pass it via reward_kwargs.verifier_instance_id or set env VERIFIER_INSTANCE_ID.
    verifier_instance_id = kwargs.get("verifier_instance_id", None) or os.getenv("VERIFIER_INSTANCE_ID", None)

    def _freeze(v):
        """Make values comparable/hashable across Hydra/OmegaConf/list inputs."""
        if isinstance(v, dict):
            return tuple(sorted((k, _freeze(val)) for k, val in v.items()))
        if isinstance(v, (list, tuple)):
            return tuple(_freeze(x) for x in v)
        return v

    # Capture the verifier-critical configuration. If this changes, we must rebuild
    # the verifier to ensure options like `max_heartbeats` actually take effect.
    current_cfg = _freeze({
        "verifier_instance_id": verifier_instance_id,
        "server_port": server_port,
        "server_host": server_host,
        "request_timeout": request_timeout,
        "batch_timeout_buffer": batch_timeout_buffer,
        "require_real_proof": require_real_proof,
        "reconstruct_proof": reconstruct_proof,
        "max_retries": max_retries,
        "max_workers": max_workers,
        "workers_per_server": workers_per_server,
        "use_async": use_async,
        "verbose": verbose,
        "enable_format_reward": enable_format_reward,
        "format_correct_score": format_correct_score,
        "lean4_success_score": lean4_success_score,
        "format_reward_method": format_reward_method,
        "cache_max_entries": cache_max_entries,
        "max_heartbeats": max_heartbeats,
    })

    # Initialize verifier only if not already cached
    if _GLOBAL_VERIFIER is None or _GLOBAL_VERIFIER_CONFIG != current_cfg:
        if _GLOBAL_VERIFIER is None:
            logger.info(f"Initializing global Lean4Verifier (use_async={use_async}, max_workers={max_workers})")
        else:
            logger.warning(
                "Reinitializing global Lean4Verifier due to config change "
                f"(old={_GLOBAL_VERIFIER_CONFIG}, new={current_cfg})"
            )
        _GLOBAL_VERIFIER = Lean4Verifier(
            server_port=server_port,
            server_host=server_host,
            request_timeout=request_timeout,
            batch_timeout_buffer=batch_timeout_buffer,
            require_real_proof=require_real_proof,
            reconstruct_proof=reconstruct_proof,
            max_retries=max_retries,
            max_workers=max_workers,
            workers_per_server=workers_per_server,
            use_async=use_async,
            verbose=verbose,
            enable_format_reward=enable_format_reward,
            format_correct_score=format_correct_score,
            lean4_success_score=lean4_success_score,
            format_reward_method=format_reward_method,
            cache_max_entries=cache_max_entries,
            max_heartbeats=max_heartbeats
        )
        _GLOBAL_VERIFIER_CONFIG = current_cfg
    
    verifier = _GLOBAL_VERIFIER

    # Cheap safety: even if a long-lived worker reuses the global verifier instance,
    # keep runtime-tunable options in sync with the current call.
    # This avoids situations where Hydra config shows `max_heartbeats` but the
    # cached verifier was created earlier with None and therefore does not inject.
    verifier.max_heartbeats = max_heartbeats

    # === Batch Mode Handling ===
    if solution_strs is not None and len(solution_strs) > 0:
        # Ensure ground_truths is present
        if ground_truths is None:
            # Fallback if not provided (should not happen in BatchRewardManager)
            ground_truths = [None] * len(solution_strs)
            
        if verbose:
            print(f"[compute_score] Batch mode: {len(solution_strs)} samples")
            
        # Run batch verification
        results = verifier.verify_batch(solution_strs, ground_truths)
        
        # Format results for RewardManager
        final_results = []
        is_truncateds = kwargs.get('is_truncateds', None)

        for i, res in enumerate(results):
             error_type = res.get('error_type', 'unknown')
             
             # Apply validity filter logic
             # Valid samples: success, verification_error, timeout
             # Invalid samples: server_error, extraction_error, etc.
             
             # NEW STRATEGY (2025-12-12): 
             # Treat truncated samples (response length >= max_length) as VALID NEGATIVE samples.
             # This applies a strong penalty to prevent the model from generating excessively long garbage.
             
             is_truncated = False
             if is_truncateds and i < len(is_truncateds):
                 is_truncated = is_truncateds[i]
             else:
                 is_truncated = res.get('is_truncated', False)

             if is_truncated:
                 # Truncated samples are valid but get a penalty score (e.g. -1.0)
                 valid = True
                 final_score = 0
             else:
                 valid = error_type in ['none', 'verification_error', 'timeout', 'trivial_solution']
                 final_score = res['score']
             
             final_results.append({
                 "score": final_score,
                 "valid": valid,
                 "error_type": error_type,
                 "error_messages": res.get('error_messages', ''),
                 "success": res.get('success', False),
                 "extracted_code": res.get('extracted_code', ''),
                 "format_correct": res.get('format_correct', None),
                 "lean4_score": res.get('lean4_score', None)
             })
        return final_results

    # === Single Item Mode Handling (Legacy) ===
    # Handle parameter compatibility
    response = solution_str if solution_str is not None else predict_str
    formal_stmt = formal_statement if formal_statement is not None else ground_truth
    
    if verbose:
        # DEBUG: Print use_async parameter (only print once or if verbose)
        print(f"[compute_score DEBUG] use_async={use_async} (type: {type(use_async)})")
    
    if response is None or formal_stmt is None:
        actual_failure_score = 0.0 if enable_format_reward else failure_score
        return {
            "score": actual_failure_score,
            "valid": False,
            "error_type": "invalid_input"
        }
    
    result = verifier.verify(response, formal_stmt)
    error_type = result.get('error_type', 'unknown')
    
    # Determine if this is a valid training sample
    # Valid samples: successful verification OR Lean4 verification errors (including timeout)
    # Invalid samples: server errors, extraction errors, exceptions, HTTP timeout
    # 
    # - 'timeout': Lean4 verification timeout (proof too complex / wrong) -> valid=True
    # - 'http_timeout': HTTP request timeout (network/server issue) -> valid=False
    valid = error_type in ['none', 'verification_error', 'timeout', 'trivial_solution']
    
    return {
        "score": result['score'],
        "valid": valid,
        "error_type": error_type,
        "error_messages": result.get('error_messages', ''),
        "success": result.get('success', False)
    }
