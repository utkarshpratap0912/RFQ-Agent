# src/agents/rfq_agent/remote_template_loader.py
from pathlib import Path
import tempfile
import requests
from typing import Tuple

from sensecloud_sdk import SenseCloudClient
from PyPDF2 import PdfReader          # only needed if some templates are PDFs

SERVER_URL = "https://api.sensecloud.ai"      # ← adjust to staging / prod
TEMPLATES_CATEGORY = "rfq_template"           # backend convention


async def fetch_rfq_template(
    *,
    token: str,
    sub_type: str,          # "goods", "services", "it_hardware", …
) -> Tuple[str, str]:
    """
    End-to-end loader: list → pick first → download → return (template_id, text).

    Returns
    -------
    template_id : str   # the SenseCloud doc_id
    template_md : str   # raw Markdown (or PDF-extracted text)
    """
    client = SenseCloudClient(SERVER_URL, token)
    docs = client.documents.list_documents(
        document_type="template",
        category=TEMPLATES_CATEGORY,
        page_size=1,                 # only need the first match
    ).get("results", [])

    # filter by doc_sub_type
    doc = next((d for d in docs if d.get("doc_sub_type") == sub_type), None)
    if doc is None:
        raise ValueError(f"No RFQ template found for sub_type='{sub_type}'")

    doc_id    = doc["id"]
    file_url  = doc["file_url"]
    file_type = doc.get("file_type", "txt").lower()

    # ---------- download ----------
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix="." + file_type)
    tmp.write(requests.get(file_url, timeout=60).content)
    tmp.close()

    # ---------- read ----------
    if file_type == "pdf":
        reader = PdfReader(tmp.name)
        text = "\n".join(p.extract_text() for p in reader.pages if p.extract_text())
    else:  # md or txt
        text = Path(tmp.name).read_text(encoding="utf-8")

    return doc_id, text
