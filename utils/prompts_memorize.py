"""Memory build phase prompt templates."""

from typing import Dict

MEMORIZE_TEMPLATES: Dict[str, str] = {

    # MedMemoryBench
    "medmemorybench_rag_memorize": """The following is a medical conversation record. Please read it carefully and remember the key information:

{context}""",

    "medmemorybench_agentic_memorize": """The following is a medical conversation record. Please read it carefully and remember the key information:

{context}""",

    # MedMemoryBench - English
    "medmemorybench_en_rag_memorize": """The following is a medical dialogue record. Please read it carefully and memorize the key information:

{context}""",

    "medmemorybench_en_agentic_memorize": """The following is a medical dialogue record. Please read it carefully and memorize the key information:

{context}""",

}
