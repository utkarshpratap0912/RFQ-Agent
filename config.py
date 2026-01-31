import os
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# Get environment variables
# EVENT_REGISTRY_API_KEY = os.getenv("EVENT_REGISTRY_API_KEY")
# SERP_API_KEY = os.getenv("SERP_API_KEY")
AZURE_OPENAI_GLOBAL_TEMPERATURE = 0
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
# SERVER_URL = os.getenv("SERVER_URL")
AZURE_OPENAI_VERSION = "2024-06-01"
AZURE_OPENAI_DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4.0-mini")
AZURE_OPENAI_MODEL_NAME = os.getenv("AZURE_OPENAI_MODEL_NAME", "gpt-4.0-mini")