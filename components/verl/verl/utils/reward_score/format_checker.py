#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Format Checker for Structured Proof Responses

This module checks if model responses follow the required structured format:
- ### Detailed Proof and Analysis
- ### Step-by-Step Abstract Plan
- ### Lean 4 Proof with `have` Statements
- ### Formal Proof

And whether valid Lean4 code can be extracted from the response.
"""

import re
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


class FormatChecker:
    """
    Checks if responses follow the structured proof format.

    Required section headers:
    1. ### Detailed Proof and Analysis
    2. ### Step-by-Step Abstract Plan
    3. ### Lean 4 Proof with `have` Statements (must use backticks)
    4. ### Formal Proof (must be followed by a complete ```lean4 or ```lean code block)
    """

    # Required section headers
    REQUIRED_SECTIONS = [
        "### Detailed Proof and Analysis",
        "### Formal Proof"
    ]
    
    def __init__(
        self,
        format_correct_score: float = 0.2,
        format_incorrect_score: float = 0.0,
        method: str = "strict"
    ):
        """
        Initialize format checker.
        
        Args:
            format_correct_score: Score for correctly formatted responses
            format_incorrect_score: Score for incorrectly formatted responses
            method: 'strict' (all-or-nothing) or 'incremental' (partial scoring)
        """
        self.format_correct_score = format_correct_score
        self.format_incorrect_score = format_incorrect_score
        self.method = method

    def check_format(self, response: str, extracted_code: str = None) -> Dict:
        """
        Check if response follows the required format.
        
        Args:
            response: Model response text
            extracted_code: Extracted Lean4 code (if None, will check if extraction is possible)
        
        Returns:
            Dict with:
                - format_correct: bool (True if perfect score)
                - format_score: float
                - missing_sections: List[str]
                - has_valid_code: bool
                - has_formal_proof_codeblock: bool
        """
        result = {
            'format_correct': False,
            'format_score': self.format_incorrect_score,
            'missing_sections': [],
            'has_valid_code': False,
            'has_formal_proof_codeblock': False
        }
        
        if not response or len(response.strip()) < 50:
            result['missing_sections'] = self.REQUIRED_SECTIONS.copy()
            return result

        # 1. Check required sections
        missing = []
        for section in self.REQUIRED_SECTIONS:
            if section not in response:
                missing.append(section)
        
        result['missing_sections'] = missing

        # Check whether "### Formal Proof" is followed by a code block
        result['has_formal_proof_codeblock'] = self._has_formal_proof_codeblock(response)

        # Check whether valid Lean4 code can be extracted
        if extracted_code is not None:
            result['has_valid_code'] = self._is_valid_lean_code(extracted_code)
        else:
            result['has_valid_code'] = self._can_extract_lean_code(response)
            
        # Compute score
        if self.method == 'incremental':
            # Incremental scoring: each satisfied check earns a partial share
            total_checks = len(self.REQUIRED_SECTIONS) + 2
            total_checks = len(self.REQUIRED_SECTIONS) + 2
            score_per_check = self.format_correct_score / total_checks
            
            current_score = 0.0

            # Section score
            present_sections_count = len(self.REQUIRED_SECTIONS) - len(missing)
            current_score += present_sections_count * score_per_check

            # Code block score
            if result['has_formal_proof_codeblock']:
                current_score += score_per_check
                
            # Valid code score
            if result['has_valid_code']:
                current_score += score_per_check

            result['format_score'] = current_score
            # In incremental mode the score is partial; use strict semantics for the boolean flag
            result['format_correct'] = (len(missing) == 0 and 
                                      result['has_formal_proof_codeblock'] and 
                                      result['has_valid_code'])
            
        else:
            # Strict mode: all conditions must pass
            if (len(missing) == 0 and
                result['has_formal_proof_codeblock'] and
                result['has_valid_code']):
                result['format_correct'] = True
                result['format_score'] = self.format_correct_score
        
        return result
    
    def _has_formal_proof_codeblock(self, response: str) -> bool:
        """
        Check if "### Formal Proof" section is followed by a complete ```lean4 or ```lean code block.
        
        Requirements:
        - Must have opening ```lean4 or ```lean
        - Must have closing ```
        - Code block must be complete (not truncated)
        
        Args:
            response: Model response text
        
        Returns:
            True if "### Formal Proof" is followed by a complete lean code block
        """
        if "### Formal Proof" not in response:
            return False

        # Find the "### Formal Proof" position
        formal_proof_idx = response.find("### Formal Proof")

        # Extract content after this section
        section_content = response[formal_proof_idx:]

        # Find the opening code fence (```lean4 or ```lean), allowing leading whitespace
        match_start = re.search(r'```\s*lean4?\s*\n', section_content, re.IGNORECASE)

        if not match_start:
            return False

        # Content after the opening fence
        code_start_idx = match_start.end()
        remaining_content = section_content[code_start_idx:]

        # Find the closing ``` (must be at start of line or after whitespace only)
        match_end = re.search(r'\n```\s*(?:\n|$)', remaining_content)

        if not match_end:
            return False

        # Check that code block is not empty
        code_content = remaining_content[:match_end.start()].strip()
        if len(code_content) < 10:  # must contain actual code
            return False
        
        return True
    
    def _is_valid_lean_code(self, code: str) -> bool:
        """
        Check if extracted code is valid Lean4 code.
        
        Basic checks:
        - Not empty
        - Contains 'theorem' or 'lemma' or 'example'
        - Has ':=' and proof content
        - Not just 'sorry'
        """
        if not code or len(code.strip()) < 20:
            return False
        
        code_lower = code.lower()

        # Must contain a theorem declaration
        has_theorem = any(kw in code_lower for kw in ['theorem', 'lemma', 'example'])
        if not has_theorem:
            return False
        
        # Must have proof content (something after :=)
        if ':=' not in code:
            return False
        
        # Cannot be just sorry (sorry allowed in body, but proof must not be only sorry)
        proof_content = code.split(':=')[-1].strip()
        if proof_content in ['sorry', 'by sorry']:
            return False
        
        return True
    
    def _can_extract_lean_code(self, response: str) -> bool:
        """
        Check if Lean4 code can be extracted from response.
        
        Looks for common Lean4 code markers:
        - ```lean or ```lean4 code blocks
        - theorem/lemma/example declarations
        """
        if not response:
            return False
        
        # Check for Lean code blocks
        has_lean_block = bool(re.search(r'```(?:lean|lean4)', response, re.IGNORECASE))

        # Or directly check for theorem declarations
        has_theorem_decl = bool(re.search(r'\b(theorem|lemma|example)\s+\w+', response, re.IGNORECASE))
        
        return has_lean_block or has_theorem_decl
    
    def check_batch(
        self, 
        responses: List[str], 
        extracted_codes: List[str] = None
    ) -> List[Dict]:
        """
        Check format for a batch of responses.
        
        Args:
            responses: List of model responses
            extracted_codes: List of extracted Lean4 codes (optional)
        
        Returns:
            List of format check results
        """
        if extracted_codes is None:
            extracted_codes = [None] * len(responses)
        
        results = []
        for response, code in zip(responses, extracted_codes):
            result = self.check_format(response, code)
            results.append(result)
        
        return results
    
    def get_statistics(self, format_results: List[Dict]) -> Dict:
        """
        Compute statistics from format check results.
        
        Args:
            format_results: List of format check results
        
        Returns:
            Dict with statistics
        """
        if not format_results:
            return {
                'total': 0,
                'format_correct_count': 0,
                'format_correct_rate': 0.0,
                'has_valid_code_count': 0,
                'has_valid_code_rate': 0.0
            }
        
        total = len(format_results)
        format_correct_count = sum(1 for r in format_results if r['format_correct'])
        has_valid_code_count = sum(1 for r in format_results if r['has_valid_code'])
        
        return {
            'total': total,
            'format_correct_count': format_correct_count,
            'format_correct_rate': format_correct_count / total if total > 0 else 0.0,
            'has_valid_code_count': has_valid_code_count,
            'has_valid_code_rate': has_valid_code_count / total if total > 0 else 0.0
        }


# ============================================================
# Convenience Functions
# ============================================================

def check_response_format(
    response: str,
    extracted_code: str = None,
    format_correct_score: float = 0.2,
    format_incorrect_score: float = 0.0
) -> Dict:
    """
    Convenience function to check a single response (STRICT mode).
    
    Args:
        response: Model response text
        extracted_code: Extracted Lean4 code
        format_correct_score: Score for correct format
        format_incorrect_score: Score for incorrect format
    
    Returns:
        Format check result dict
    """
    checker = FormatChecker(
        format_correct_score=format_correct_score,
        format_incorrect_score=format_incorrect_score
    )
    return checker.check_format(response, extracted_code)


def check_batch_format(
    responses: List[str],
    extracted_codes: List[str] = None,
    format_correct_score: float = 0.2,
    format_incorrect_score: float = 0.0
) -> List[Dict]:
    """
    Convenience function to check a batch of responses (STRICT mode).
    
    Args:
        responses: List of model responses
        extracted_codes: List of extracted Lean4 codes
        format_correct_score: Score for correct format
        format_incorrect_score: Score for incorrect format
    
    Returns:
        List of format check results
    """
    checker = FormatChecker(
        format_correct_score=format_correct_score,
        format_incorrect_score=format_incorrect_score
    )
    return checker.check_batch(responses, extracted_codes)

