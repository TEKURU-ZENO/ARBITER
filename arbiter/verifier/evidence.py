"""Evidence Retriever extracting textual spans and code AST structures from responses."""

import ast
import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class EvidenceSnippet(BaseModel):
    """An extracted piece of ground truth evidence from candidate response or reference."""
    snippet_id: str
    text: str
    source_type: str = "text"  # 'text', 'code', 'ast_node'
    relevance_score: float = 0.0
    ast_structures: List[str] = Field(default_factory=list)


class EvidenceRetriever:
    """Retrieves relevant evidence spans and inspects AST structures to verify claims."""

    @classmethod
    def extract_code_blocks(cls, text: str) -> List[str]:
        """Extract markdown fenced code blocks."""
        code_pattern = re.compile(r"```(?:\w+)?\n(.*?)```", re.DOTALL)
        matches = code_pattern.findall(text)
        return [m.strip() for m in matches if m.strip()]

    @classmethod
    def inspect_python_ast(cls, code: str) -> List[str]:
        """Parse Python code and extract high-level structural features."""
        structures = []
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    structures.append(f"def {node.name}")
                elif isinstance(node, ast.AsyncFunctionDef):
                    structures.append(f"async def {node.name}")
                elif isinstance(node, ast.ClassDef):
                    structures.append(f"class {node.name}")
                elif isinstance(node, ast.Import):
                    for n in node.names:
                        structures.append(f"import {n.name}")
                elif isinstance(node, ast.ImportFrom):
                    structures.append(f"from {node.module} import ...")
                elif isinstance(node, (ast.For, ast.AsyncFor)):
                    structures.append("for_loop")
                elif isinstance(node, ast.While):
                    structures.append("while_loop")
                elif isinstance(node, ast.Try):
                    structures.append("try_except_block")
                elif isinstance(node, (ast.ListComp, ast.DictComp, ast.SetComp)):
                    structures.append("comprehension")
                elif isinstance(node, ast.Lambda):
                    structures.append("lambda")
        except Exception:
            # Code may be partial snippet or non-Python
            pass
        return list(dict.fromkeys(structures))  # preserve unique

    @classmethod
    def retrieve_evidence(
        cls,
        claim_text: str,
        target_concept: Optional[str],
        candidate_response: str,
        reference_text: Optional[str] = None,
        top_k: int = 3,
    ) -> List[EvidenceSnippet]:
        """Retrieve the most relevant evidence snippets from the response and reference."""
        corpus: List[Dict[str, Any]] = []

        # 1. Inspect Python Code Blocks and ASTs
        code_blocks = cls.extract_code_blocks(candidate_response)
        for idx, cb in enumerate(code_blocks):
            ast_nodes = cls.inspect_python_ast(cb)
            corpus.append({
                "text": cb,
                "source_type": "code",
                "ast_structures": ast_nodes,
            })

        # 2. Inspect Text Sentences
        sentences = re.split(r"(?<=[.!?])\s+|\n+", candidate_response)
        for s in sentences:
            s_clean = s.strip()
            if len(s_clean) >= 15:
                corpus.append({
                    "text": s_clean,
                    "source_type": "text",
                    "ast_structures": [],
                })

        # 3. Reference Sentences (if available)
        if reference_text:
            ref_sentences = re.split(r"(?<=[.!?])\s+|\n+", reference_text)
            for r in ref_sentences:
                r_clean = r.strip()
                if len(r_clean) >= 15:
                    corpus.append({
                        "text": f"[Ground Truth Reference] {r_clean}",
                        "source_type": "reference",
                        "ast_structures": [],
                    })

        # Score relevance between claim/concept and each corpus candidate
        search_terms = set(re.findall(r"\w+", claim_text.lower()))
        if target_concept:
            search_terms.update(re.findall(r"\w+", target_concept.lower()))

        scored_snippets = []
        for i, item in enumerate(corpus):
            item_text = item["text"].lower()
            item_tokens = set(re.findall(r"\w+", item_text))

            # Add bonus for AST matching if concept is in ast structures
            ast_bonus = 0.0
            for ast_s in item["ast_structures"]:
                if target_concept and target_concept.lower() in ast_s.lower():
                    ast_bonus += 2.0

            overlap = len(search_terms & item_tokens)
            score = (overlap / max(1, len(search_terms))) + ast_bonus

            scored_snippets.append((score, i, item))

        # Sort by relevance descending
        scored_snippets.sort(key=lambda x: x[0], reverse=True)

        results: List[EvidenceSnippet] = []
        for rank, (score, orig_idx, item) in enumerate(scored_snippets[:top_k], 1):
            results.append(
                EvidenceSnippet(
                    snippet_id=f"ev_{rank:02d}",
                    text=item["text"],
                    source_type=item["source_type"],
                    relevance_score=round(score, 3),
                    ast_structures=item["ast_structures"],
                )
            )

        return results
