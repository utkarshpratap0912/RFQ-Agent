import os
import json
import random
import string
from datetime import datetime, date
from typing import Dict, Any, List, Annotated

from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool, InjectedToolArg
from langgraph.prebuilt import InjectedState
from langgraph.types import Command, Send
from langchain_core.tools.base import InjectedToolCallId

from services.llm import LLMClient

REQUIRED_KEYS_MD = """### Mandatory RFQ Fields

#### Core RFQ Metadata
- Company name/Agency name
- Procurement title
- Procurement reference number
- Release date
- Deadline for Questions
- Deadline for Quotes

#### Buyer Identity & Address
- Buyer’s legal name
- Buyer website
- Buyer city

#### Point of Contact & Submission
- Point of Contact name
- Point of Contact title/role
- Point of Contact email
- Submission email or GETS address

#### Commercial Terms
- Offer validity period

#### Scope (Goods / Services)
- Goods description
- Example goods
- Services description
- Example services

#### Capability & Capacity Requirements
- Required experience / track record
- Required skills / capability
- Required processes / capacity
- Required solution
- Required timeframe
- Broader Outcomes

#### Scoring Scale
- Scoring Scale
- EXCELLENT (9–10)
- GOOD (7–8)
- ACCEPTABLE (5–6)
- RESERVATIONS (3–4)
- SERIOUS RESERVATIONS (1–2)
- UNACCEPTABLE (0)
"""

@tool("generate_rfq_tool", return_direct=False, parse_docstring=True)
async def generate_rfq_tool(
    tool_call_id: Annotated[str, InjectedToolCallId],
    state: Annotated[dict, InjectedState],
    *,
    config: Annotated[RunnableConfig, InjectedToolArg],
) -> Dict[str, Any]:
    """
Generate an RFQ document based on user input, validating inputs and classifying the request.

This tool will:
  1. Extract the user query from the state and use the LLM to parse it into key-value pairs, validating against required fields.
  2. Ensure all required fields, including Scoring Scale subfields, are present with non-empty, meaningful values.
  3. If validation fails, return a message listing missing fields and halt execution.
  4. If validation passes, classify the query into 'goods' or 'services' and extract metadata.
  5. Load the appropriate template (rfq_goods.md or rfq_services.md) based on classification.
  6. Generate a unique RFQ number and normalize dates.
  7. Populate the template with extracted data, removing buyer-only instructions and embedding the contract template as-is.
  8. Output a cleaned Markdown document with formal procurement language.

Args:
      No extra args—`tool_call_id`, `state`, and `config` are injected by LangGraph.

Returns:
  A `Command(update={ ... })` dict containing:
    - `messages`: [ToolMessage] wrapping the generated RFQ Markdown or validation error
    - `generated_rfq`: the final RFQ Markdown (if successful)
    - `current_step`: "rfq_generation_complete" (if successful) or "validation_failed"
    """

    # ── 1) Extract user query ───────────────────────────────────────────────
    # user_q = state.get("final_query", "").strip()
    # if not user_q:
    #     return {
    #         "messages": [ToolMessage(
    #             content="❌ No user query provided.",
    #             tool_call_id=tool_call_id
    #         )],
    #         "current_step": "validation_failed"
    #     }
    
    messages = state.get("messages", [])
    if not messages:
        return {
            "messages": [ToolMessage(
                content="❌ No messages provided in chat history.",
                tool_call_id=tool_call_id
            )],
            "current_step": "validation_failed",
            "generated_rfq": None
        }

    # Format chat history as a string
    chat_history = "\n\n---\n\n".join(
        f"{msg.__class__.__name__}: {msg.content.strip()}" for msg in messages
    )

    # ── 2) Validate fields using LLM ─────────────────────────────────────────
    VALIDATION_PROMPT = """
    You are an expert procurement assistant tasked with validating RFQ input fields.

    **Your job**:
    1. Below is a list of **required fields** for generating an RFQ and the **chat history** containing user-provided input (e.g., Markdown tables, free text, or mixed formats, with messages separated by "---"). Messages are labeled by type (e.g., HumanMessage, ToolMessage).
    2. Parse the chat history to extract all provided fields and their values as key-value pairs:
    - For Markdown tables in HumanMessage, treat each row as a field-value pair, handling sections like "Evaluation Criteria & Weightings" or "Scoring Scale" as subfields.
    - For free text in HumanMessage (e.g., "1. name: Sensecloud AI, 2. city: Edinburgh"), identify fields based on context.
    - Ignore ToolMessage content unless it prompts for missing fields, which may be followed by a HumanMessage providing those fields.
    3. Compare the extracted fields against the required field names, accounting for:
    - Exact matches or predefined synonyms (e.g., "Government agency name" is equivalent to "Company name/Agency name").
    - **Semantic similarity**, where field names are matched to required fields based on meaning (e.g., "Contact Person" or "Primary Contact" may match "Point of Contact name"; "Delivery Address" or "delvery location" may match "Buyer street address" or "Buyer city").
    - Ignore parenthetical qualifiers like "(day month year)" in field names.
    4. For the "Scoring Scale" section, ensure all subfields (Scoring Scale, EXCELLENT (9–10), GOOD (7–8), ACCEPTABLE (5–6), RESERVATIONS (3–4), SERIOUS RESERVATIONS (1–2), UNACCEPTABLE (0)) are present with non-empty, meaningful values (e.g., descriptions for each scoring level, not just the section header).
    5. A field is considered missing if:
    - It is not present in the extracted fields (after accounting for exact matches, synonyms, or semantic similarity).
    - It has an empty, null, or placeholder value (e.g., "N/A", "", "-").
    - For "Scoring Scale" subfields, if any subfield is missing or lacks a meaningful description (e.g., a description that clearly defines the scoring level).
    6. Return a JSON object with two keys:
    - "missing_fields": a list of missing required field names, using the exact names from the required fields list.
    - "extracted_fields": a dictionary of all extracted key-value pairs, preserving the original field names as provided.
    7. Do not include fields that are present with valid values in "missing_fields".
    8. If the input contains a section like "Evaluation Criteria & Weightings" or "Scoring Scale", parse its subfields (e.g., "Price", "EXCELLENT (9–10)") and check them against the required "Scoring Scale" subfields, using semantic matching where applicable.
    9. Ensure all extracted fields are included in "extracted_fields", even those not in the required fields list.
    10. When performing semantic matching, prioritize clear intent (e.g., "Delivery Location" matches "Buyer city" or "Buyer street address" if it describes a location; "Contact Email" matches "Point of Contact email" if it’s an email address).
    11. If multiple messages provide the same field, use the most recent non-empty value from a HumanMessage.
    12. Output nothing else—just the JSON object.

    **Required Fields**:
    ```markdown
    {required_keys_md}
    ```

    **Chat History**:
    ```markdown
    {chat_history}
    ```

    **Output**:
    A JSON object with "missing_fields" (list) and "extracted_fields" (dictionary).
""".strip()

    llm = LLMClient()
    validation_response = await llm.run_prompt([SystemMessage(content=VALIDATION_PROMPT.format(
        required_keys_md=REQUIRED_KEYS_MD,
        chat_history=chat_history
        
    ))])
    validation_response = validation_response.replace("```json","").replace("```","").strip()
    print("validation Response: ",validation_response)
    validation_result = json.loads(validation_response)
    print("validation Result: ",validation_result)
    
    missing_fields = validation_result.get("missing_fields", [])
    extracted_fields = validation_result.get("extracted_fields", {})

    if missing_fields:
        return Command(
            update={
                "messages": [ToolMessage(
                    content=f"In order to generate the RFQ, kindly provide the missing details: {', '.join(missing_fields)}",
                    tool_call_id=tool_call_id
                )],
                "current_step": "validation_failed",
                "generated_rfq": None  # Ensure no RFQ is generated
            }
        )

    # ── 3) Classify query and extract metadata ───────────────────────────────
    user_q_formatted = "\n".join(f"{key}: {value}" for key, value in extracted_fields.items())
    CLASSIFICATION_PROMPT = """
You are an RFQ-extraction expert. You will receive a user’s RFQ input text as key-value pairs.

Your job, in one step:
1. Infer two keys:
   • "category": either "goods" or "services"
   • "subcategory": if goods → "equipment" or "materials"; if services → "professional" or "operational"
2. Choose exactly one of these template filenames:
   rfq_goods.md
   rfq_services.md
3. If both goods and services are mentioned, prioritize the category with the more detailed description (e.g., longer text or more specific details in "Goods description" or "Services description"). If unclear, default to "goods".
4. Pull out every piece of information provided in the input, preserving the field names and values as they appear.
5. Return **only** a single JSON object containing:
   - "category"
   - "subcategory"
   - "template"
   - all other extracted fields (omit any that weren’t mentioned)
Nothing else—just valid JSON.
<<<
{user_q}
>>>
""".strip()

    classification_response = await llm.run_prompt([SystemMessage(content=CLASSIFICATION_PROMPT.format(user_q=user_q_formatted))])
    extracted = json.loads(getattr(classification_response[0], "content", "{}") if isinstance(classification_response, list) else "{}")

    # Fallback if classification fails
    if not extracted.get("template"):
        extracted = {
            "category": "goods",
            "subcategory": "materials",
            "template": "rfq_goods.md",
            **extracted_fields
        }

    # ── 4) Load template ─────────────────────────────────────────────────────
    templates_dir = os.path.join(os.path.dirname(__file__), "..", "templates")
    template_path = os.path.normpath(os.path.join(templates_dir, extracted["template"]))
    if not os.path.isfile(template_path):
        return {
            "messages": [ToolMessage(
                content=f"❌ Missing template file: {template_path}",
                tool_call_id=tool_call_id
            )],
            "current_step": "validation_failed",
            "generated_rfq": None
        }

    with open(template_path, "r", encoding="utf-8") as tf:
        template_body = tf.read()

    # ── 5) Build RFQ metadata & full payload ─────────────────────────────────
    today = datetime.now().date()
    rfq_number = f"RFQ-{today.strftime('%Y%m%d')}-" + "".join(
        random.choices(string.ascii_uppercase + string.digits, k=4)
    )
    issuance_date = today.strftime("%d %B %Y")

    raw_tl = extracted.get("timeline", {})
    timeline = dict(raw_tl) if isinstance(raw_tl, dict) else {}
    delivery_deadline = timeline.get("delivery_date", issuance_date)
    if isinstance(delivery_deadline, date):
        delivery_deadline = delivery_deadline.strftime("%d %B %Y")

    full_payload = {
        "rfq_number": rfq_number,
        "issuance_date": issuance_date,
        "submission_deadline": delivery_deadline,
        **extracted,
    }

    # ── 6) Load approved contract template ───────────────────────────────────
    contract_md_path = os.path.join(templates_dir, "contracts", "lite-contract-template.md")
    contract_content = ""
    if os.path.isfile(contract_md_path):
        with open(contract_md_path, "r", encoding="utf-8") as cf:
            contract_content = cf.read()

    # ── 7) Generation prompt ─────────────────────────────────────────────────
    GENERATE_RFQ_SYSTEM = f"""
You are an expert procurement assistant.
Note: 'from' in any portion of the template refers to the Supplier Information.

Below is a raw RFQ *template* in Markdown. It still contains BUYER-ONLY instructions (which you must **remove**) and bracketed placeholders like `[insert name]` (which you must **fill**).

**Your tasks**:
1. **Remove** any buyer-only instruction lines (any text that reads like guidance rather than a placeholder).
2. **Preserve** every heading, list structure, table, and placeholder bracket except for any header with "Instructions for LLM". These exceptions are meant only for you to read and implement the instructions for the rest of the section in the RFQ.
3. The output document shall commence with a Heading "Request for Quotes".
4. **Fill in** each remaining bracketed placeholder using the JSON below, matching key names to placeholder cues (or use “N/A” if the data is missing). Double cross-check for the values in the JSON to be able to fit in the placeholder values correctly.
5. **In the template, any placeholder like:
    name:, email id:, designation if any shall be filled by the buyer details and no other person or entity should be taken into consideration.
6. **In sections like:
        [Name of buyer]
        [Website]
        [Street address]
        [City]
    , there is a direct placeholder and the output for such section is:
    Name of buyer - [Name of buyer]
    Website - [Website]
    Street address - [Street address]
    City - [City]
7. **TEMPLATE SECTION: ### What we don’t want
    Include this section if there are outcomes or tasks that the buyer does not want.
    If no such data is provided, remove the section entirely.
8. **Output only** the final, cleaned and populated Markdown document—no extra commentary.
9. **The output should adopt a formal procurement tone, using terms like ‘shall’, ‘must’, and ‘in accordance with’, precise verbs such as ‘submit proposals by’ or ‘award to highest-scoring’, and clear noun phrases like ‘warranty period of 24 months’. Avoid the use of casual tonality and keep it highly professional and formal.
10. **Double check to remove any unwanted characters in the output like '/','\'...unless it’s an .md or .json syntax.
11. **All dates must only be formatted in the format: `DD Month YYYY` (e.g., `29 August 2025`).
12. **Double check for any misalignment of the bullet structure.
13. **Amongst the detailed set of sections, delete the entire subsection whose answer is intended to be "N/A". We don’t want "N/A" in the elaborated segments.
14. **CONTRACT INSERTION**
    - **Automatically detect** any heading or placeholder whose title contains the word “contract” (case-insensitive).
    - **Replace** that section with the full contents of the approved contract template below.
    - **Do not** modify or fill any of its placeholders—**embed it exactly** as provided below under `{{contract_content}}`.
15. **OUTPUT**
    - **Do NOT** re-print or echo the raw template itself at the end—only return the **filled** RFQ inclusive of the raw Contract Template.

---

### TEMPLATE
{template_body}

---

### DATA TO MERGE
```json
{json.dumps(full_payload, indent=2)}
```

### APPROVED CONTRACT TEMPLATE
{contract_content}
"""

    # ── 8) Call LLM for generation ───────────────────────────────────────────
    generation_response = await llm.run_prompt([SystemMessage(content=GENERATE_RFQ_SYSTEM)])
    generated_rfq = getattr(generation_response[0], "content", "").strip() if isinstance(generation_response, list) else str(generation_response).strip()

    # ── 9) Package for LangGraph state ───────────────────────────────────────
    return Command(
        update={
            "messages": [ToolMessage(content=generated_rfq, tool_call_id=tool_call_id)],
            "generated_rfq": generated_rfq,
            "current_step": "rfq_generation_complete"
        }
    )