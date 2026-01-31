# src/agents/rfq_agent/tools/generate_rfq.py

import os
import json
import random
import string
from datetime import datetime, date
from typing import Any, Dict, Annotated


from langchain_core.messages import SystemMessage, AIMessage
from src.services.llm import LLMClient
from state import State
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, Send

from langchain_core.tools import tool, InjectedToolArg
from langgraph.prebuilt import InjectedState
from langchain_core.messages import ToolMessage
from langchain_core.tools.base import InjectedToolCallId
from utils.template_loader import fetch_rfq_template
from langchain_openai import AzureChatOpenAI
from config import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_DEPLOYMENT_NAME,
    AZURE_OPENAI_VERSION,
    AZURE_OPENAI_GLOBAL_TEMPERATURE,
    AZURE_OPENAI_MODEL_NAME
)
# def validate

llm = AzureChatOpenAI(
            model=AZURE_OPENAI_MODEL_NAME,
            temperature=AZURE_OPENAI_GLOBAL_TEMPERATURE,
            include_response_headers=True,
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
            openai_api_key=AZURE_OPENAI_API_KEY,
            openai_api_version=AZURE_OPENAI_VERSION,
            deployment_name=AZURE_OPENAI_DEPLOYMENT_NAME,
        )

# llm = LLMClient

REQUIRED_KEYS_MD = """### Mandatory RFQ Fields

#### Core RFQ Metadata
- Company name/Agency name
- Procurement title
- Procurement reference number
- Release date (day month year)
- Deadline for Questions (time day month year)
- Deadline for Quotes (time day month year)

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
- Offer validity period (months)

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



@tool("generate_rfq_tool_2", return_direct=False, parse_docstring=True)
async def generate_rfq_tool_2(
    tool_call_id: Annotated[str, InjectedToolCallId],
    state: Annotated[dict, InjectedState],
    *,
    config: Annotated[RunnableConfig, InjectedToolArg],
    # final_query: str

) -> Dict[str, Any]:
    """
Generate a complete RFQ from a free-form user query.
This tool will:
  1. Classify the user’s RFQ text into requirements and pick a template.
  2. Validate completeness against the mandatory field list. If any fields are missing the tool returns an AIMessage listing them and stops.
  3. Merge metadata and requirements into that template via the LLM.
  4. Return the filled RFQ as Markdown.

Args:
  No extra args—everything is pulled from state["final_query"] and state.

Returns:
  A dict with:
    - messages: [ToolMessage] wrapping the final document or [AIMessage] listing missing fields
    - rfq_document: the final Markdown when complete
    - current_step: generation_complete or awaiting_additional_inputs
"""


    # def validate_quey
    
    async def validate_rfq_input(user_text: str) -> str:
        prompt = """
            You are a senior procurement analyst.

            Objective
            ---------
            Decide whether **USER_TEXT** contains *all* mandatory RFQ fields listed in **REQUIRED_KEYS**.
            Treat synonyms/paraphrases as equivalent.

            USER_TEXT
            {user_text}

            REQUIRED_KEYS
            {REQUIRED_KEYS_MD}

            Output one single line of JSON only:
            {{"status":"COMPLETE"}}
            or
            {{"status":"INCOMPLETE","missing_fields":[...]}}
            Do not wrap in back-ticks.
        """.format(
            user_text=user_text,
            REQUIRED_KEYS_MD=REQUIRED_KEYS_MD
            ).strip()
        history = state.get("messages", [])
        verdict = await llm.ainvoke([SystemMessage(content=prompt), *history])
        print("Verdict: ",verdict)
        return ""


    # ─── 1) Grab the user's final_query ─────────────────────────────────────────
    user_q = state.get("final_query", "").strip()
    if not user_q:
        print("⚠️ classify_requirements: no final_query in state")
        return {}
    
    
     # ─── 2) Validate mandatory fields ────────────────────────────────────────
    verdict_text = await validate_rfq_input(user_q)
    if "INCOMPLETE" in verdict_text:
        # return only the raw verdict if incomplete
        
        print("I am here")
        return {
            "validation_verdict": verdict_text,
            "current_step": "validation_complete",
            "messages": [ToolMessage(content=verdict_text, tool_call_id=tool_call_id)]
        }
    
    # ─── 2) Classification prompt & extract ────────────────────────────────────
    CLASSIFICATION_PROMPT = """
You are an RFQ‐extraction expert. You will receive a user’s free‐form RFQ text. 

Your job, in one step:

1. Infer two keys:
   • "category": either "goods" or "services"
   • "subcategory": if goods → "equipment" or "materials"; if services → "professional" or "operational"

2. Choose exactly one of these template filenames:
   rfq_goods.md
   rfq_services.md

3. Pull out every other piece of information you find—delivery dates, item lists (with descriptions, quantities, units, specs), payment terms, currency, buyer info, quality standards, special instructions, submission deadlines, contract duration, contact person, etc.  Use the same field names you see in the text.

Return **only** a single JSON object containing:
- "category"
- "subcategory"
- "template"      (your chosen filename)
- all other extracted fields (omit any that weren’t mentioned)

Nothing else—just valid JSON.
<<<
{user_q}
>>>
""".strip()

    resp = await llm.ainvoke([SystemMessage(content=CLASSIFICATION_PROMPT)])
    try:
        extracted = json.loads(resp)
    except json.JSONDecodeError:
        return {
            "classification_error":  (
            "❌ I couldn’t parse your RFQ. "
            "Please rephrase or add more structure."
        )
        }
        
     
        ##
        
    # sub_type = extracted.get("subcategory", "goods")   # e.g. "goods" / "services"
    
    if not isinstance(extracted, dict):
        return {
            "classification_error": "❌ Expected a JSON object from the extractor."
        }
        
    tmpl = extracted.get("template", "")
    if tmpl not in {"rfq_goods.md", "rfq_services.md"}:
        return {"generation_error": f"⚠️ Unknown template choice: {tmpl}"}

    # ─── 3) Load template body ──────────────────────────────────────────────────
    templates_dir = os.path.join(os.path.dirname(__file__), "..", "templates")
    template_path = os.path.normpath(os.path.join(templates_dir, tmpl))
    if not os.path.isfile(template_path):
        return {"generation_error": f"❌ Missing template file: {template_path}"}
    with open(template_path, "r", encoding="utf-8") as tf:
        template_body = tf.read()

    # ─── 4) Build RFQ metadata & full payload ─────────────────────────────────
    today = datetime.now().date()
    rfq_number = f"RFQ-{today.strftime('%Y%m%d')}-" + "".join(
        random.choices(string.ascii_uppercase + string.digits, k=4)
    )
    issuance_date = today.strftime("%d %B %Y")  # e.g. "29 August 2025"

    # normalize timeline field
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

    # ─── 5) Load approved contract template (if you want to inject it later) ───
    contract_md_path = os.path.join(templates_dir, "contracts", "lite-contract-template.md")
    contract_content = ""
    if os.path.isfile(contract_md_path):
        with open(contract_md_path, "r", encoding="utf-8") as cf:
            contract_content = cf.read()

    # ─── 6) Generation prompt ──────────────────────────────────────────────────
    GENERATE_RFQ_SYSTEM = f"""
You are an expert procurement assistant. 
Note: 'from' in any portion of the template refers to the Supplier Information. 

Below is a raw RFQ *template* in Markdown.  It still contains BUYER-ONLY instructions (which you must **remove**) and bracketed placeholders like `[insert name]` (which you must **fill**).

**Your tasks**:
1. **Remove** any buyer-only instruction lines (anything that reads like guidance rather than a placeholder).
2. **Preserve** every heading, list structure, table, and placeholder bracket except for any header with "Instructions for LLM". These exceptions will be meant only you to read and implement the instructions for the rest of the section in the RFQ.
3. The output document shall commence with a Heading "Request for Qoutes"
4. **Fill in** each remaining bracketed placeholder using the JSON below, matching key names to placeholder cues (or use “N/A” if the data is missing). Double cross-check for the values in the json to be able to fit in the placeholder values correctly.
5. **In the template, any placeholder like: 
    name:, email id:, designation if any shall be filled by the buyer details and no other person or entity should be taken into consideration.
    Example:
    Input:
    Buyer Name - Apple Inc
    Procurement Title - Data Enrichment Services for Spend Analytics
    Brief Description of What’s Needed (2–3 lines max) - We are seeking a supplier to provide spend classification and data enrichment services for government procurement transactions.
    Quantity or Scope - Historical spend data (~5 Million line items) and monthly updates
    Key Dates
    Deadline to Submit Quotes (date & time) 30 Jun 2025; Expected Start Date (approximate is fine) - 15 July 2025
    Point of Contact
    Tim Cook; tim.cook@apple.com
    Contract Duration - 2 years + 1-year extension
    Delivery Location - Remote delivery; access to secure cloud portal will be provided.
    
    Template:
    Request for Quotes (RFQ)

    by: \[insert name of the company\]
    Output:
    by: Apple Inc
    
    Template:
    ### How to contact us

    - - 1. Contact us through our Point of Contact via email.
            2.  Our Point of Contact:

    **Name:** \[insert the name of the contact person\]

    **Title/role:** \[insert their title or role and the unit they work in\]

    **Email address:** \[insert email address\]
    Output:
    ### How to contact us

    - - 1. Contact us through our Point of Contact via email.
            2.  Our Point of Contact:

    **Name:** Tim Cook

    **Title/role:** N/A
    **Email address:** tim.cook@apple.com
6. ** In sections like:
        \[Name of buyer\]

        \[Website\]

        \[Street address\]

        \[City\]
        
    , there is a direct placeholder and the output for such section is:"Apple Inc

                                                                        N/A

                                                                        N/A

                                                                        N/A"
                                                                        
    Correct Output: 
    "
    Name of buyer- Apple Inc

        Website- N/A

        Street address- N/A

        City- N/A
    ". Create your own interpreted tags before the placeholders where it is just a placeholder [] and nothing before in the same line.
    

7. **TEMPLATE SECTION: ### What we don’t want

    Include this section if there are outcomes or tasks that the buyer don’t want.
    CURRENT OUTPUT:
    What we don’t want
    N/A
    
    INTENDED OUTPUT: 
    LLM Removes the section.
8. **Output only** the final, cleaned and populated Markdown document—no extra commentary.
9. **The output should adopt a formal procurement tone, using terms like ‘shall’, ‘must’, and ‘in accordance with’, precise verbs such as ‘submit proposals by’ or ‘award to highest-scoring’, and clear noun phrases like ‘warranty period of 24 months’. Avoid the use of casual tonality and keep it highly professional and formal.
10. **Double check to remove any unwanted characters in the output like '/','\'...unless its an .md or .json syntax
11. **All the data must only be formatted in the format: `DD Month YYYY` (e.g. `29 August 2025`)
12. **Double check for any misalignment of the bullet structure

13. ** Amongst the detailed set of sections, Delete the entire sub section whose anwser is intended to "N/A". We dont want "N/A" in the elaborated segments.
    
14. **CONTRACT INSERTION**  
    - **Automatically detect** any heading or placeholder whose title contains the word “contract” (case-insensitive).  
    - **Replace** that section with the full contents of the approved contract template below.  
    - **Do not** modify or fill any of its placeholders—**embed it exactly** as provided below under `{{contract_content}}`.
    - **Do not** fill any placeholder withing the '{{contract_content}}`

15. **OUTPUT**  
    -  **Do NOT** re-print or echo the raw template itself at the end—only return the **filled** RFQ inclusive of the raw Contract Template.

---

### TEMPLATE  
{template_body}

---

### DATA TO MERGE  
```json
{json.dumps(full_payload, indent=2)}

### APPROVED CONTRACT TEMPLATE
{contract_content}

"""


    draft = await llm.ainvoke([SystemMessage(content=GENERATE_RFQ_SYSTEM)])
    final_md = draft

    # ─── 7) Return as AIMessage + update state ────────────────────────────────
    # return {
    #     "rfq_document": final_md,
    #     "current_step": "generation_complete",
    #     "messages": [
    #         ToolMessage(
    #             content=final_md,
    #             tool_call_id=tool_call_id,
    #         )
    #     ],
    # }
    
    return Command(
        update={
            "messages": [ToolMessage(content=final_md, tool_call_id=tool_call_id)],
            "rfq_document": final_md,
            "current_step": "generation_complete",
        }
    )