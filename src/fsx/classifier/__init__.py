"""D3 - the GenAI gateway: assigns a Template ID (PL_1..PL_8 / BS_1..BS_8) to a statement or note line.

Module map: `agent` (the fixed six-step agent), `catalogue` (templates.db + answer schema), `embedder`
(shortlist), `clients` (llama.cpp/OpenAI-compatible and in-process Transformers), `prompt`, `cache`.
The shared data types live in `fsx.core.types`. Everything public is re-exported here.
"""
from fsx.classifier.agent import (CATCH_ALL, CONFIDENCE_THRESHOLD, MAX_STEPS, QUICK_ACCEPT_MARGIN,
                                  QUICK_ACCEPT_TAU, TemplateClassifier, enriched_query)
from fsx.classifier.cache import LRUCache
from fsx.classifier.catalogue import (DEFAULT_TEMPLATES_DB, build_answer_model, catalogue_version,
                                      load_templates)
from fsx.classifier.clients import HFTransformersClient, LLMClient, OpenAICompatClient
from fsx.classifier.embedder import Embedder, LexicalEmbedder
from fsx.classifier.prompt import SYSTEM_PROMPT, build_user_prompt
from fsx.core.types import Assignment, BatchResult, LineContext, Method, RunStatus, Template

__all__ = [
    "Assignment", "BatchResult", "CATCH_ALL", "CONFIDENCE_THRESHOLD", "DEFAULT_TEMPLATES_DB", "Embedder",
    "HFTransformersClient", "LLMClient", "LRUCache", "LexicalEmbedder", "LineContext", "MAX_STEPS", "Method",
    "OpenAICompatClient", "QUICK_ACCEPT_MARGIN", "QUICK_ACCEPT_TAU", "RunStatus", "SYSTEM_PROMPT", "Template",
    "TemplateClassifier", "build_answer_model", "build_user_prompt", "catalogue_version", "enriched_query",
    "load_templates",
]
