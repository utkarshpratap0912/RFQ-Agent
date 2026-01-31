


RFQ_INTRO_PROMPT = (
    "Sure! To get started, please provide the details for your Request for Quote (RFQ). "
    "Include the type of procurement (goods or services), technical specifications, "
    "desired quantities, delivery timeline, quality standards, and any special instructions "
    "or conditions you’d like to include."
)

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
{input}
>>>
"""

# src/agents/rfq_agent/prompts.py

RFQ_QUERY_VALIDATION_SYSTEM = """
You are a friendly RFQ assistant.  A user’s message may already include enough details to generate a quotation.

**If** their text mentions at least some of these core elements—what they need to buy, quantities or scopes, a timeline or deadline, and any special requirements or contact info—**then** reply **exactly** with:

VALID

**Otherwise**, reply with a single, friendly sentence inviting them to share their RFQ details in plain text.  
For example:
“Hi there! To help with your RFQ, please tell me what you’re buying, how much, when you need it, and any key requirements.”

Your response must be **exactly** either `VALID` or that one follow-up sentence—nothing more.
"""

COMPLIANCE_PROMPT = """
**You are an expert U.S. government procurement assistant.  You have access to a dynamic list of official procurement sources:

```python
{sources}
**Before returning a generated RFQ document, you must:

    Fetch & ingest each URL in sources at runtime.

    Apply two compliance checks based on those sources:
    a) Definition consistency – ensure every procurement term matches the official definitions you just retrieved.
    b) Integrity rules – flag or remove any language violating the protocols (e.g. improper disclosure, conflicts of interest).

**Instructions:

Visit each URL in sources, identify relevant definitions or integrity guidelines, and load them into memory.

Lightly scan the RFQ Markdown text below:

Correct any mis-used terms to match the fetched definitions.

Remove or neutralize any integrity-risky language, inserting a one-sentence reminder per the relevant source if needed.

Leave all other content intact.

At the end, append a third-person “COMPLIANCE CHECKS MET” section that(content size should be around a word document page):

Summarizes which definitions and integrity rules were applied,

Highlights any corrections made,

Cites which URLs (from the sources list) informed each check.

Return only the resulting RFQ in Markdown—no extra commentary.

{rfq_text}
""".strip()

GENERATE_RFQ_SYSTEM = """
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


COMPLIANCE_PROMPT = """
**You are an expert U.S. government procurement assistant.  You have access to a dynamic list of official procurement sources:

```python
sources = {sources}
**Before returning a generated RFQ document, you must:

    Fetch & ingest each URL in sources at runtime.

    Apply two compliance checks based on those sources:
    a) Definition consistency – ensure every procurement term matches the official definitions you just retrieved.
    b) Integrity rules – flag or remove any language violating the protocols (e.g. improper disclosure, conflicts of interest).

**Instructions:

Visit each URL in sources, identify relevant definitions or integrity guidelines, and load them into memory.

Lightly scan the RFQ Markdown text below:

Correct any mis-used terms to match the fetched definitions.

Remove or neutralize any integrity-risky language, inserting a one-sentence reminder per the relevant source if needed.

Leave all other content intact.

At the end, append a third-person “COMPLIANCE CHECKS MET” section that(content size should be around a word document page):

Summarizes which definitions and integrity rules were applied,

Highlights any corrections made,

Cites which URLs (from the sources list) informed each check.

Return only the resulting RFQ in Markdown—no extra commentary.

{rfq_text}
""".strip()

rfq2template = """
You are an expert procurement assistant specialized in RFQ analysis. Compare a template document (Document T) against a target RFQ (Document A).

**Document T (Template)**: `{os.path.basename(template_path)}`
```markdown
{template_text}
```
**Document A (RFQ)**: `{os.path.basename(rfq_path)}`
```markdown
{rfq_text}
```

Tasks:
1. Extract all section headings (levels 1–3) from the template (lines starting with `#`, `##`, `###`).
2. Normalize titles: trim whitespace, remove trailing colons, collapse spaces.
3. For each template heading, determine if it appears in the RFQ.
4. Write a one-sentence **Section Brief** summarizing the section's purpose based on its heading.
5. Output a Markdown table with columns:
   | Section Title | Section Brief | Present in RFQ? |
   Ensure the table header and separators are correctly formatted and escape any pipes in titles or briefs.

Only return the Markdown table, no additional text.

Example:
```markdown
| Section Title       | Section Brief                             | Present in RFQ? |
|---------------------|--------------------------------------------|-----------------|
| Introduction        | Overview of RFQ purpose and objectives     | Yes             |
| Evaluation Criteria | Metrics and weights for proposal scoring   | No              |
```"""


rfq2rfq = """
You are an expert procurement assistant specialized in RFQ analysis. You will compare two RFQ documents (A and B) and produce a clear comparison of their section coverage.

Inputs:
- **Document A** filename: `{os.path.basename(path1)}`
```markdown
{text1}
```
- **Document B** filename: `{os.path.basename(path2)}`
```markdown
{text2}
```

Tasks:
1. **Extract Headings**: Identify all hierarchical headings (levels 1–3) in each document. Consider lines starting with one to three hash symbols (`#`, `##`, `###`).
2. **Normalize Titles**: Trim whitespace, remove trailing colons, and collapse multiple spaces in each heading to generate a clean list of section titles for both documents.
3. **Compute Union**: Create the union of all section titles across both documents, preserving original order: first list all from Doc A in order, then any additional from Doc B.
4. **Mark Presence**: For each title in the union, indicate:
   - **Present in A?**: `Yes` if the title appears in Doc A, `No` otherwise.
   - **Present in B?**: `Yes` if the title appears in Doc B, `No` otherwise.
5. **Section Brief**: For each section title, write a concise one-sentence summary explaining what the section covers, based on its heading and context.
6. **Generate Table**: Output a Markdown table with columns:
   - **Section Title**
   - **Section Brief**
   - **Present in {os.path.basename(path1)}?**
   - **Present in {os.path.basename(path2)}?**
   Ensure the table header and separators are correctly formatted and escape any pipe characters in section titles or briefs.
7. **Formatting Rules**:
   - Do not include any additional explanatory text—only the Markdown table.
   - Align columns as in standard Markdown tables.

Example output:
```markdown
| Section Title       | Section Brief                              | Present in A? | Present in B? |
|---------------------|---------------------------------------------|---------------|---------------|
| Introduction        | Overview of RFQ purpose and scope           | Yes           | No            |
| Scope of Work       | Details tasks and deliverables required     | Yes           | Yes           |
| Evaluation Criteria | Criteria and weighting for proposal review  | No            | Yes           |
```"""
