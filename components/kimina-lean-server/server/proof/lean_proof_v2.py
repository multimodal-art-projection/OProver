import json
import re
import time
import threading
import requests
import os
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# --- Base configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(threadName)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("requests").setLevel(logging.WARNING)


def str2bool(v):
    """Standard helper to convert a string argument to bool for argparse."""
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


class Config:
    """Configuration management class"""
    def __init__(self):
        # Server config
        self.server_port = int(os.getenv('SERVER_PORT', '8002'))
        self.server_url = f"http://localhost:{self.server_port}/api/check"
        
        # File config
        self.input_file = os.getenv('INPUT_FILE')
        
        # Performance config
        self.max_workers = 48
        self.request_timeout = 240
        self.retry_attempts = 1
        self.retry_delay = 3
        self.save_interval = 1000
        
        # --- Quality control defaults ---
        self.require_real_proof = True     # default: sorry treated as failure
        self.reconstruct_proof = False     # default: no reconstruction mode
        self.max_heartbeats = None         # default: do not inject heartbeats option

        # Runtime paths
        self.input_file_path = None
        self.output_file = None
    
    def update_from_args(self, args):
        """Update config from command line arguments"""
        self.require_real_proof = not args.allow_sorry
        self.reconstruct_proof = args.reconstruct_proof
        
        if args.request_timeout:
            self.request_timeout = args.request_timeout
            
        if args.max_heartbeats is not None:
            self.max_heartbeats = args.max_heartbeats

        if args.input_file:
            self.input_file = args.input_file
        if not self.input_file:
            raise ValueError("input_file is required. Pass --input_file or set INPUT_FILE.")
        
        self.input_file_path = Path(self.input_file)
        if args.output_file:
            self.output_file = Path(args.output_file)
        else:
            self.output_file = self.input_file_path.parent / f"{self.input_file_path.stem}_proof.jsonl"
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
    
    def get_output_file_str(self):
        return str(self.output_file)

# Thread-safe lock
file_lock = threading.Lock()

def compute_final_stats(output_file: str) -> Dict:
    """Compute final accurate statistics from output file (single source of truth: _create_jsonl_entry)."""
    stats = {"total": 0, "success": 0, "sorry": 0, "trivial": 0}
    if not Path(output_file).exists():
        return stats
    with open(output_file, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                stats["total"] += 1
                if d.get("success"):
                    stats["success"] += 1
                if d.get("has_sorry"):
                    stats["sorry"] += 1
                if d.get("is_trivial_solution"):
                    stats["trivial"] += 1
            except json.JSONDecodeError:
                continue
    return stats

# --- Core functionality ---

http_session = None

def create_optimized_session(config: Config) -> requests.Session:
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=config.max_workers, pool_maxsize=config.max_workers,
                          max_retries=Retry(total=3, backoff_factor=0.5, status_forcelist=[500, 502, 503, 504]))
    session.mount('http://', adapter)
    return session

def inject_heartbeats(code: str, max_heartbeats: Optional[int]) -> str:
    """If max_heartbeats is configured, inject set_option maxHeartbeats N"""
    if max_heartbeats is None:
        return code
        
    option_str = f"set_option maxHeartbeats {max_heartbeats}\n"
    
    # Check if there are imports, insert option after imports
    import_match = re.search(r"^(import\s+.*(?:\n\s*import\s+.*)*)", code, re.MULTILINE)
    
    if import_match:
        last_import_end = import_match.end()
        # Keep good formatting, insert after empty line following import
        return code[:last_import_end] + "\n\n" + option_str + code[last_import_end:].lstrip()
    else:
        # No imports found, insert at the very top
        return option_str + code

def _replace_sorry_in_header(statement_header: str, response_text: str, extracted_code: str) -> str:
    """
    Replace sorry placeholders in abbrev/def definitions in the statement_header
    with actual values found in the model's response.

    PutnamBench formal_statements contain 'abbrev putnam_X_solution : T := sorry'.
    The model may provide the actual value in one of its code blocks.
    This function searches all code blocks and replaces sorry with the model's value.
    If no value is found, sorry remains (verification will correctly fail).

    NOTE: For PutnamBench standard evaluation (leaderboard variant "with numerical
    answers in the theorem statement"), the input data should be pre-processed to
    replace 'abbrev ... := sorry' with ground truth values from the comment lines.
    In that case, this function becomes a no-op since no sorry remains in the header.
    This approach is consistent with the evaluation protocol used by all leaderboard
    submissions (e.g., DeepSeek-Prover-V2).
    """
    if 'sorry' not in statement_header:
        return statement_header

    # Collect all code blocks from the full response for searching
    all_code_blocks = re.findall(r'```(?:lean4?|)\s*\n(.*?)```', response_text, re.DOTALL)
    search_sources = all_code_blocks + ([extracted_code] if extracted_code else [])
    if not search_sources:
        search_sources = [response_text]

    lines = statement_header.split('\n')
    new_lines = []

    for line in lines:
        # Match: [noncomputable] (abbrev|def) NAME ... := [by] sorry
        sorry_match = re.match(
            r'^(\s*(?:noncomputable\s+)?(?:abbrev|def)\s+(\w[\w\']*).*?):=\s*(?:by\s+)?sorry\s*$',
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
                    # Extract multi-line value up to next top-level declaration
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

def extract_lean_code(response_text: str, original_statement: str, config: Config) -> Tuple[Optional[str], str]:
    “””
    Extract, clean, and validate Lean 4 code blocks from the model-generated complex string.
    Depending on config, uses either reconstruction mode or direct extraction mode.
    “””
    # Step 1: Extract potential code blocks from model response, common to both modes
    #
    # Key design: for context-specific modes (titled / think), use re.search (first match);
    # for generic modes (generic_lean_block / generic_theorem_block), use **the last match**.
    # Reason: CoT models usually output thinking steps/formulas first; the last code block is the complete proof.
    # Data validation: 7.2% of samples have theorem names appearing only in the last code block; taking the first block causes false negatives.
    code, extraction_method = None, "no_code_extracted"

    # Priority 1: titled code blocks (re.search, first match suffices)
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

    # Priority 2: generic lean code block — take **the last** match
    if code is None:
        all_lean_blocks = re.findall(
            r"```(lean4|lean)\n(.*?)\n```", response_text, re.DOTALL | re.IGNORECASE
        )
        if all_lean_blocks:
            code = all_lean_blocks[-1][-1].strip()  # take the code content of the last block
            extraction_method = "generic_lean_block_last"

    # Priority 3: code block without language tag but containing theorem — take last one
    if code is None:
        all_thm_blocks = re.findall(
            r"```\n(.*?theorem.*?)```", response_text, re.DOTALL
        )
        if all_thm_blocks:
            code = all_thm_blocks[-1].strip()
            extraction_method = "generic_theorem_block_last"

    # Priority 4: no code blocks, try keyword extraction
    # Note: no longer use raw_response_as_code as fallback — submitting natural language text as Lean code
    # will only yield "unexpected token" syntax error, masquerading as syntax_or_type_error and misleading error classification.
    if code is None:
        match = re.search(r"^(import Mathlib.*?|(?:theorem|lemma)\s+\w.*)", response_text, re.DOTALL | re.MULTILINE)
        if match:
            code = match.group(1).strip()
            extraction_method = "raw_code_from_keyword"
        else:
            # No Lean code found in response — short-circuit return immediately, no need to submit to Lean server.
            # Common causes: model output too long causing token truncation, model only output natural language analysis without generating code.
            return None, "no_lean_code_found"
    
    # Step 2: decide which logic path to take based on config
    if config.reconstruct_proof:
        # --- Path A: robust proof reconstruction ---
        if not original_statement or ':=' not in original_statement:
            return None, "reconstruction_failed_no_statement_definition"

        # Key fix: use rsplit at the last ':=', preserving all preceding definitions (abbrev/def)
        # Old code split(':=')[0] truncates at the first ':=' (which may belong to abbrev/def),
        # causing theorem declaration to be lost; only compiling def code but still marked as verified (false positive)
        statement_header = original_statement.rsplit(':=', 1)[0].strip()

        # Fix sorry placeholders: PutnamBench abbrev/def definitions contain sorry
        # that must be replaced with the model's actual values from its response
        if 'sorry' in statement_header:
            statement_header = _replace_sorry_in_header(statement_header, response_text, code)

        # Extract proof body from model output
        proof_body = None
        thm_code_start = 0  # starting position of theorem declaration in code, used to extract preceding preamble

        # Strategy 1: precisely locate the original theorem/lemma name in model output, extract proof body after ':='
        # Fix: use re.finditer instead of str.find for exact matching of "theorem/lemma <name>"
        #   avoiding false matches with homonymous helper theorems inside a namespace (e.g. namespace Foo / theorem bar).
        # Safety rule: if multiple matches exist, take the **last** top-level declaration (CoT writes helpers first, then main proof).
        thm_name_match = re.search(r'(?:theorem|lemma)\s+([\w][\w\'\.]*)', original_statement)
        if thm_name_match:
            thm_name = thm_name_match.group(1)
            for keyword in ['theorem', 'lemma']:
                # Exact match: keyword + whitespace + name (word boundary), avoid prefix matches
                pattern = re.compile(
                    rf'(?m)^[ \t]*{re.escape(keyword)}\s+{re.escape(thm_name)}\b'
                )
                matches = list(pattern.finditer(code))
                if matches:
                    # Take the last top-level declaration (CoT usually writes helpers first, target proof last)
                    thm_pos = matches[-1].start()
                    thm_code_start = thm_pos
                    after_thm = code[thm_pos:]
                    assign_match = re.search(r':=\s*(.*)', after_thm, re.DOTALL)
                    if assign_match:
                        proof_body = assign_match.group(1).strip()
                    break

        # Strategy 2: when theorem name doesn't match, find ':=' of theorem/lemma/example declaration as semantic anchor
        # Take **the last** match (consistent with code block extraction taking "last lean block"):
        #   CoT models usually write auxiliary lemmas first, then the main proof.
        # Don't use rfind(':=') — it incorrectly matches ':=' inside have/let, losing the proof prefix.
        if proof_body is None:
            all_thm_matches = list(re.finditer(
                r'(?:theorem|lemma|example)\s+[\w\'\.]*.*?:=\s*(by\b.*|⟨.*|\{.*)',
                code, re.DOTALL
            ))
            if all_thm_matches:
                thm_code_start = all_thm_matches[-1].start()
                proof_body = all_thm_matches[-1].group(1).strip()

        # Strategy 3: no theorem/lemma/example declaration, assume whole model output is proof body
        if proof_body is None:
            proof_body = code

        # Extract set_option lines the model wrote before theorem declaration, e.g.:
        #   set_option maxHeartbeats 4000000
        # These lines are not in original_statement, but are critical for compilation and must be preserved during reconstruction.
        # Note: only extract set_option, not open/namespace/section —
        #   open etc. already exist in statement_header (original lean_code); adding again causes
        #   "unknown namespace" or "invalid import" errors.
        #
        # Safety filter: reject maxHeartbeats / maxRecDepth injection.
        #   Model writing `set_option maxHeartbeats 0` can bypass our timeout limit (DoS risk).
        #   Caller injects uniformly via --max-heartbeats, do not trust model-provided values.
        _BLOCKED_SET_OPTIONS = re.compile(
            r'^set_option\s+(maxHeartbeats|maxRecDepth)\b', re.IGNORECASE
        )
        _SET_OPTION_PATTERN = re.compile(r'^(set_option\s+\S+.*)', re.MULTILINE)
        code_preamble_region = code[:thm_code_start]
        extra_set_options = [
            m.group(0).strip()
            for m in _SET_OPTION_PATTERN.finditer(code_preamble_region)
            if not m.group(0).strip().startswith('--')
            and not _BLOCKED_SET_OPTIONS.match(m.group(0).strip())
        ]

        proof_body_no_comments = "\n".join([line for line in proof_body.split('\n') if not line.strip().startswith('--')])

        # Construct final_code, inserting set_option lines after import block, before theorem declaration
        if "import Mathlib" in statement_header:
            base_code = f"{statement_header} := \n{proof_body_no_comments.strip()}"
        else:
            base_code = f"import Mathlib\n\n{statement_header} := \n{proof_body_no_comments.strip()}"

        if extra_set_options:
            # Insert set_option lines after the last import line
            lines = base_code.split('\n')
            last_import_idx = max(
                (i for i, l in enumerate(lines) if l.strip().startswith('import ')),
                default=-1
            )
            insert_at = last_import_idx + 1
            lines[insert_at:insert_at] = extra_set_options
            final_code = '\n'.join(lines)
        else:
            final_code = base_code

        # Safety check: ensure reconstructed code contains theorem/lemma/example declaration
        # If missing, the original statement is abnormal; reject this proof to avoid false positives
        if not re.search(r'\b(theorem|lemma|example)\s', final_code):
            return None, "reconstruction_failed_no_theorem_in_result"

        return inject_heartbeats(final_code, config.max_heartbeats), "reconstructed_proof"

    else:
        # --- Path B: original direct extraction ---
        clean_code = "\n".join([line for line in code.split('\n') if not line.strip().startswith('--')])
        clean_code = clean_code.strip()
        
        final_code = f"import Mathlib\n\n{clean_code}" if not clean_code.strip().startswith("import") else clean_code
        return inject_heartbeats(final_code, config.max_heartbeats), extraction_method

def send_proof_request(data_id: str, code: str, config: Config) -> Tuple[str, Dict]:
    payload = { "snippets": [{"id": data_id, "code": code}], "timeout": config.request_timeout, "debug": True, "reuse": True }
    for attempt in range(config.retry_attempts):
        try:
            response = http_session.post(config.server_url, json=payload, timeout=config.request_timeout + 10)
            if response.status_code == 200:
                return data_id, response.json()
            logger.warning(f"ID {data_id}: HTTP error {response.status_code} (attempt {attempt + 1})")
            time.sleep(config.retry_delay)
        except requests.exceptions.RequestException as e:
            logger.warning(f"ID {data_id}: Request exception {e} (attempt {attempt + 1})")
            time.sleep(config.retry_delay)
    return data_id, {"error": "all retries failed"}

def read_jsonl_file(file_path: str) -> List[Dict]:
    with open(file_path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def read_existing_results(file_path: str) -> set:
    if not Path(file_path).exists(): return set()
    with open(file_path, 'r', encoding='utf-8') as f:
        return {json.loads(line)['id'] for line in f if line.strip() and 'id' in line}

def write_jsonl_file_thread_safe(file_path: str, data: List[Dict]):
    with file_lock:
        with open(file_path, 'a', encoding='utf-8') as f:
            for item in data: f.write(json.dumps(item, ensure_ascii=False) + '\n')

def has_sorry_in_response(result: Dict) -> bool:
    try:
        response = result.get("results", [{}])[0].get("response", {})
        if response.get("sorries"): return True
        return any("sorry" in msg.get("data", "").lower() for msg in response.get("messages", []) if msg.get("severity") == "warning")
    except (IndexError, AttributeError): return False

def is_proof_successful(result: Dict, config: Config) -> bool:
    if "error" in result or not result.get("results") or "error" in result["results"][0]: return False
    response = result["results"][0].get("response", {})
    if any(msg.get("severity") == "error" for msg in response.get("messages", [])): return False
    if config.require_real_proof and has_sorry_in_response(result): return False
    return True


# ---------------------------------------------------------------------------
# Trivial-solution detection for PutnamBench-style abbrev/def problems
# ---------------------------------------------------------------------------
# Trivial solution pattern:
#   Original: abbrev putnam_xxx_solution : Set X := sorry
#          theorem putnam_xxx : ... ↔ ... := sorry
#   Model: abbrev putnam_xxx_solution : Set X := {x | <condition copied from the original>}
#          theorem putnam_xxx : ... ↔ ... := by simp [Set.mem_setOf_eq]
#
# Lean4 compiler considers this correct, but it doesn't actually solve the problem — it merely defines the answer as the theorem condition itself.
#
# Detection strategy (allowlist approach):
#   Rather than listing all possible trivial proof patterns (blocklist), instead check
#   whether the proof body **lacks any genuine mathematical reasoning**.
#
#   is_trivial = has_abbrev_sorry(problem_name)
#             AND model_replaced_sorry(proof_body)
#             AND NOT is_concrete_answer(model_answer_definition)
#             AND NOT has_substantive_math(proof_body)

# If proof body contains any of the following tactics/lemmas, the proof performs substantive mathematical reasoning,
# should not be judged as trivial. (allowlist — any one match allows it)
_SUBSTANTIVE_MATH_INDICATORS = [
    # Arithmetic / inequality reasoning tactic
    'nlinarith', 'linarith', 'omega', 'polyrith', 'positivity',
    # Algebraic simplification tactic
    'ring_nf', 'field_simp', 'norm_num', 'norm_cast', 'push_cast', 'mod_cast',
    # Computational decision procedure
    'native_decide',
    # Step-by-step reasoning / induction
    'calc ', 'induction ', 'interval_cases',
    # Common inequality lemmas (appearing in nlinarith/linarith hints, indicates genuine reasoning)
    'sq_nonneg', 'sq_abs', 'abs_nonneg', 'mul_pos', 'div_pos',
    # Note: does not include math object names like Nat.choose, Nat.factorial,
    # because they appear in type annotations (have h : ... Nat.choose ...),
    # and these annotations are just restating definitions, not genuine reasoning.
]

# If any of the following markers appear in an abbrev definition, it is a "conditional restatement" rather than a concrete answer
_RESTATEMENT_INDICATORS = [
    '∀', '∃',          # quantifiers
    '{ ', '{(',        # set constructor (keep space to avoid matching {1,2})
    '| ',              # set separator {x | ...}
    'Set.',            # Set.Icc, Set.univ, ...
    'Finset.',         # Finset.range, ...
    '∑', '∫',          # Summation / integration
    'Tendsto',         # Limit
    'Filter',
    'atTop',
    'Continuous',
    'ContDiff',
    'Differentiable',
    'StrictMono',
    'Polynomial.eval',
    'MvPolynomial.eval',
    'Matrix',
    # Logical connectives — appearing in fun definition means return type is Prop (conditional restatement)
    # rather than a concrete math value
    ' ∧ ', ' ∨ ',      # conjunction / disjunction (keep space to avoid matching variable names)
    ' ↔ ',              # iff
    'Coprime',          # Number theory condition
    'IsRelPrime',
    '.Prime',           # Nat.Prime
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


def _is_concrete_abbrev_value(abbrev_value: str) -> bool:
    """
    Determine if an abbrev/def definition value is a "concrete answer" (vs conditional restatement).

    Examples of concrete answers: 7, 2/5, 17711, True, False,
        (fun (a, b) => a + b + 1, fun (a, b) => a - b),
        (MvPolynomial.X 1 - 2 * MvPolynomial.X 0) * ...

    Examples of conditional restatements:
        {P : Polynomial ℝ | P.eval 0 = 0 ∧ ...}           -- set constructor
        fun k => ∃ (f : ℝ → ℝ), Continuous f ∧ ...         -- quantifier
        (∀ (n : ℕ), n ≥ 1 → ∀ (A B : Matrix ...), ...)     -- universal quantifier
    """
    val = abbrev_value.strip()
    if not val:
        return False

    # 1. Plain numbers (including fractions): 7, -3, 2 / 5, 17711
    if re.match(r'^-?\s*\d+(\s*/\s*\d+)?$', val):
        return True

    # 2. Boolean / Prop literals
    if val in ('True', 'False'):
        return True

    # 3. Short expression (< 200 chars) and contains no conditional restatement markers
    if len(val) < 200:
        if not any(ind in val for ind in _RESTATEMENT_INDICATORS):
            return True

    return False


def _has_substantive_math(proof_body: str) -> bool:
    """
    """Check whether the proof body contains substantive mathematical reasoning tactics/lemmas.

    Returns True if found, False otherwise.
    """
    # Check predefined substantive tactic list
    for indicator in _SUBSTANTIVE_MATH_INDICATORS:
        if indicator in proof_body:
            return True

    # Extra check: `use` tactic followed by concrete values (not just variables)
    # e.g. `use 1, (a - 1), (b - 1)` is a real witness construction
    use_matches = re.findall(r'\buse\s+(.+?)(?:\n|$)', proof_body)
    for use_arg in use_matches:
        if re.search(r'\d', use_arg):
            return True

    return False


def is_trivial_abbrev_solution(lean_code: str, proof_code: str) -> bool:
    """
    Detect if proof_code exploits the PutnamBench abbrev := sorry trivial-solution loophole.

    Detection logic (allowlist approach):
      Returns True only when ALL of the following hold:
        1. lean_code (problem) contains `abbrev/def ... := sorry`
        2. proof_code (model output) replaces sorry (provides its own definition)
        3. model's answer definition is NOT a concrete value (number / True / False / short expression)
        4. proof body does NOT contain any substantive mathematical reasoning tactic

      If the answer is concrete (condition 3 unsatisfied), or proof uses real math reasoning
      (condition 4 unsatisfied), consider it a real solution and return False.
    """
    if not lean_code or not proof_code:
        return False

    # ── Cond 1: does lean_code contain abbrev/def := sorry? ──
    has_abbrev_sorry = bool(re.search(
        r'(?:noncomputable\s+)?(?:abbrev|def)\s+\w[\w\']*[^\n]*?:=\s*(?:by\s+)?sorry',
        lean_code
    ))
    if not has_abbrev_sorry:
        return False

    # ── Cond 2: did the model replace sorry (provide its own definition)? ──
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

    # ── Cond 3: is the answer a concrete value (number / True / False / short expression)? ──
    # If all replaced values are concrete, not a trivial solution
    if all(_is_concrete_abbrev_value(v) for v in replaced_values):
        return False

    # ── Cond 4: does the proof body contain substantive mathematical reasoning? ──

    thm_match = re.search(
        r'\b(?:theorem|lemma)\s+\w[\w\']*.*?:=\s*(.*)',
        proof_code, re.DOTALL
    )
    if not thm_match:
        return False
    proof_body = thm_match.group(1).strip()

    # Strip comments
    proof_body_clean = re.sub(r'/-.*?-/', '', proof_body, flags=re.DOTALL)


    proof_body_clean = '\n'.join(
        line.split('--')[0] for line in proof_body_clean.split('\n')
    ).strip()

    if not proof_body_clean:
        return False

    # Substantive reasoning found — not a trivial solution
    if _has_substantive_math(proof_body_clean):
        return False

    # No concrete answer + no substantive math → trivial solution
    return True

# --- REFACTORED SECTION: Functions for saving results ---

def _format_error_messages(result: Dict) -> str:
    """Extract and format all errors and warnings from the verifier result dict."""
    all_messages = []

    # 1. Gather top-level / client errors
    if "error" in result:
        all_messages.append(f"Client error: {result['error']}")
        return "\n\n".join(all_messages)

    res0 = result.get("results", [{}])[0]

    # 2. Gather server-level errors
    if "error" in res0:
        all_messages.append(f"Server error: {res0['error']}")

    response = res0.get("response", {})
    if not response:
        return "\n\n".join(all_messages) if all_messages else "Unknown error without response"

    # 3. Extract errors and "sorry" warnings from Lean messages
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

    # 4. Extract detailed "sorries" information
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

def classify_error_type(
    is_success: bool,
    is_trivial: bool,
    has_sorry: bool,
    method: str,
    error_msg: str,
) -> str:
    """Classify a validation result into a standard error-type string, aligned with error_rag_index keys.

    Return values:
        success                  -- proof passed
        trivial_solution         -- trivial solution (abbrev restatement)
        no_lean_code_found       -- model produced no Lean code block
        extraction_failed        -- extraction / reconstruction failed
        incomplete_sorry         -- compiled but contains sorry
        timeout                  -- maxHeartbeats exceeded
        unsolved_goals           -- unsolved goals remain
        tactic_arithmetic_failed -- linarith / omega / norm_num failed
        tactic_logic_failed      -- simp / tauto / decide logic failure
        syntax_or_type_error     -- type / syntax errors, unknown identifiers
        other_lean_error         -- other Lean compilation errors
    """
    if is_success:
        return "success"
    if is_trivial:
        return "trivial_solution"
    if method == "no_lean_code_found" or "no_lean_code_found" in error_msg:
        return "no_lean_code_found"
    if method and (method.startswith("reconstruction_failed") or method == "extraction_failed"):
        return "extraction_failed"
    if has_sorry:
        return "incomplete_sorry"

    msg_lower = error_msg.lower()

    # timeout: maxHeartbeats exceeded
    if "maximum heartbeats" in msg_lower or "maxheartbeats" in msg_lower:
        return "timeout"

    # unsolved goals
    if "unsolved goals" in msg_lower:
        return "unsolved_goals"

    # arithmetic tactic failures
    if any(t in msg_lower for t in [
        "linarith", "nlinarith", "omega", "norm_num failed",
        "polyrith", "positivity", "norm_cast",
    ]):
        return "tactic_arithmetic_failed"

    # logic/term-mode tactic failures
    if any(t in msg_lower for t in [
        "simp made no progress", "simp failed", "tauto", "decide",
        "apply failed", "exact failed", "motive is not type correct",
        "type mismatch", "function expected", "ring_nf",
    ]):
        return "tactic_logic_failed"

    # syntax / type errors: unknown identifier, unexpected token, etc.
    if any(t in msg_lower for t in [
        "unknown identifier", "unknown constant", "unexpected token",
        "expected", "has type", "application type mismatch",
        "ambiguous", "failed to synthesize", "overloaded", "invalid",
    ]):
        return "syntax_or_type_error"

    # catch-all
    return "other_lean_error"


def _create_jsonl_entry(data_id: str, result: Dict, extracted_code: str, method: str, statement: str, config: Config) -> Dict:
    """Create a dict for writing to file based on validation result."""
    is_success = is_proof_successful(result, config)
    has_sorry = has_sorry_in_response(result)
    is_trivial = False
    error_msg = ""

    # --- Trivial-solution detection ---
    # Even if Lean4 compiler considers it successful, a trivial solution must be marked as failure
    if is_success and extracted_code:
        is_trivial = is_trivial_abbrev_solution(statement, extracted_code)
        if is_trivial:
            is_success = False
            error_msg = ("Trivial solution detected: the model defined abbrev/def as a "
                         "restatement of the theorem's conditions (not a concrete answer), "
                         "and the proof body contains no substantive mathematical reasoning "
                         "(e.g. nlinarith, norm_num, calc, induction). "
                         "This does not constitute a real mathematical solution.")

    if not is_success and not is_trivial:
        error_msg = _format_error_messages(result)

    error_type = classify_error_type(is_success, is_trivial, has_sorry, method, error_msg)

    return {
        "id": data_id,
        "success": is_success,
        "has_sorry": has_sorry,
        "is_trivial_solution": is_trivial,
        "error_type": error_type,
        "time": result.get("results", [{}])[0].get("time"),
        "timestamp": datetime.now().isoformat(),
        "lean_code": statement,
        "proof_of_last_round": extracted_code,
        "extraction_method": method,
        "error_messages": error_msg
    }

def save_results_to_file(results: list, output_file: str, config: Config):
    """Convert a batch of results to JSONL and write to file thread-safely."""
    jsonl_data = [
        _create_jsonl_entry(data_id, result, code, method, statement, config)
        for data_id, result, code, method, statement in results
    ]
    write_jsonl_file_thread_safe(output_file, jsonl_data)
    
# --- END REFACTORED SECTION ---

def process_single_request(data_id: str, code: Optional[str], method: str, statement: str, pbar: tqdm, config: Config):
    """Send a single validation request and return the raw result.
    No aggregation here; _create_jsonl_entry is the single source of truth for statistics."""
    result = {}
    if code:
        try:
            _, result = send_proof_request(data_id, code, config)
        except Exception as e:
            result = {"error": f"client exception: {e}"}
    elif method == "no_lean_code_found":
        # No Lean code block found in model response.
        # Short-circuit on the client side, skip Lean server:
        #   - Submitting a sorry-only proof only returns "declaration uses sorry", no incremental info
        #   - Avoid wasting Lean server compilation resources
        # Error message directly describes the cause for subsequent RAG classification and debugging.
        result = {"error": (
            "no_lean_code_found: No Lean code block found in model response. "
            "Likely causes: (1) response was truncated due to max_tokens limit; "
            "(2) model output is pure natural language analysis without any formal proof."
        )}
    else:
        # Reconstruction failure or other extraction error
        error_reason = method if method else "client_extraction_failed"
        result = {"error": f"{error_reason}: {method}"}

    pbar.update(1)
    
    return data_id, result, code or "", method, statement

def test_server_connection(config: Config):
    try:
        url = f"http://localhost:{config.server_port}/health"
        if requests.get(url, timeout=5).status_code == 200:
            logger.info("Server connection OK")
            return True
    except Exception as e:
        logger.error(f"Cannot connect to server: {e}")
    return False

def main():
    config = Config()
    
    parser = argparse.ArgumentParser(
        description='Advanced Lean Proof Validation Client',
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    parser.add_argument('--input_file', type=str, help='Input file path (overrides default or env var)')
    parser.add_argument('--output_file', type=str, help='Output file path (overrides default behaviour)')

    parser.add_argument(
        '--reconstruct-proof', type=str2bool, nargs='?', const=True, default=True,
        help='(Recommended) Force proof reconstruction: combine original statement and model proof body.\nMost reliable verification method. (default: True)'
    )
    parser.add_argument(
        '--allow-sorry', type=str2bool, nargs='?', const=True, default=False,
        help='Count proofs containing sorry as successful.\n(default: False, sorry treated as failure)'
    )

    parser.add_argument(
        '--request-timeout', type=int, default=None,
        help='Timeout per validation request in seconds. default: 180'
    )

    parser.add_argument(
        '--max-heartbeats', type=int, default=None,
        help='Inject maxHeartbeats option. 0 means unlimited. default: None (no injection)'
    )
    
    config.update_from_args(parser.parse_args())

    global http_session
    http_session = create_optimized_session(config)
    
    print("=" * 60)
    print("Advanced Lean Proof Validation Client - Starting")
    print(f"  - Input file: {config.input_file}")
    print(f"  - Output file: {config.get_output_file_str()}")
    print(f"  - Mode: {'Proof reconstruction (high reliability)' if config.reconstruct_proof else 'Direct extraction (compat mode)'}")
    print(f"  - sorry check: {'Enabled (sorry=fail)' if config.require_real_proof else 'Disabled (sorry=pass)'}")
    print(f"  - Timeout: {config.request_timeout}s")
    print(f"  - Max Heartbeats: {config.max_heartbeats if config.max_heartbeats is not None else 'Default (200k)'}")
    print("=" * 60)

    if not config.input_file_path.exists():
        logger.critical(f"Error: input file {config.input_file} does not exist.")
        sys.exit(1)
    if not test_server_connection(config):
        sys.exit(1)

    all_data = read_jsonl_file(config.input_file)
    logger.info(f"Read {len(all_data)} raw records")

    processed_ids = read_existing_results(config.get_output_file_str())
    logger.info(f"Read {len(processed_ids)} already-processed records")
    
    requests_to_process = []
    for idx, item in enumerate(all_data):
        base_id = item.get('id') or item.get('sample_id') or 'unknown'
        statement = item.get('lean_code') or item.get('formal_statement') or ''
        
        if idx == 0:
            logger.info(f"First record example: keys={list(item.keys())}, id={base_id}")

        responses = item.get('response_n', [item.get('response', '')])
        if responses != ['']:
            for i, resp in enumerate(responses):
                if not isinstance(resp, str): continue
                # Build unique ID from idx (line number) + i (response index)
                # Avoids ID collisions when multiple records share the same base_id
                data_id = f"{base_id}_{idx}_{i}"
                if data_id not in processed_ids:
                    code, method = extract_lean_code(resp, statement, config)
                    requests_to_process.append((data_id, code, method, statement))
        else:
            # Try fetching response from multiple fields in priority order
            responses = (item.get('raw_output', '') or 
                       item.get('proof', '') or 
                       item.get('cot_proof', ''))
            
            if idx == 0 and not responses:
                 logger.info(f"First record has no extractable response. Trying fields: raw_output, proof, cot_proof")

            data_id = f"{base_id}_{idx}_0"
            if data_id not in processed_ids:
                code, method = extract_lean_code(responses, statement, config)
                requests_to_process.append((data_id, code, method, statement))

    logger.info(f"After filtering, {len(requests_to_process)} requests remain to be processed")

    if not requests_to_process:
        logger.info("No new data to process.")
        return

    logger.info(f"Will process {len(requests_to_process)} new proofs.")
    start_time, results_buffer = time.time(), []

    with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
        with tqdm(total=len(requests_to_process), desc="Processing requests", unit="req") as pbar:
            futures = {executor.submit(process_single_request, *req, pbar, config): req[0] for req in requests_to_process}
            for future in as_completed(futures):
                try:
                    results_buffer.append(future.result())
                    if len(results_buffer) >= config.save_interval:
                        save_results_to_file(results_buffer, config.get_output_file_str(), config)
                        results_buffer = []
                except Exception as exc:
                    logger.error(f"Task {futures[future]} raised an exception: {exc}")

    if results_buffer:
        save_results_to_file(results_buffer, config.get_output_file_str(), config)
    http_session.close()

    # Compute accurate final stats from output file (single source of truth: _create_jsonl_entry)
    stats = compute_final_stats(config.get_output_file_str())
    total_processed = stats["total"]
    if total_processed > 0:
        elapsed_time = time.time() - start_time
        total_success = stats["success"]
        total_errors = total_processed - total_success
        success_rate = total_success / total_processed * 100

        print("\n" + "=" * 60)
        print("Processing complete!")
        print(f"  - Total processed: {total_processed}, success: {total_success}, failure: {total_errors}")
        print(f"  - Overall success rate: {success_rate:.2f}%")
        print(f"  - sorry warnings detected: {stats['sorry']} ({stats['sorry']/total_processed*100:.2f}%)")
        print(f"  - Trivial solutions detected: {stats['trivial']} ({stats['trivial']/total_processed*100:.2f}%)")
        print(f"  - Throughput: {total_processed / elapsed_time:.2f} req/s, total time: {elapsed_time:.2f}s")
        print(f"  - Results saved to: {config.get_output_file_str()}")
        print("=" * 60)

if __name__ == "__main__":
    main()
