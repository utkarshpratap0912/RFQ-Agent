import json
import datetime
from typing import Dict, Any, Optional
from langgraph.store.base import BaseStore, SearchItem, Item
from langchain_core.runnables import RunnableConfig

class MemoryStore:
    """
    A simple memory store for RFQ agent, mirroring the Risk agent's persistence layer.
    """
    SEARCH_LIMIT = 10
    STORE_PROFILE_KEY = "profile"

    def __init__(
        self,
        store: Optional[BaseStore],
        config: RunnableConfig,
    ):
        self.store = store
        self.config = config
        self.user_id = self._get_user_id(config)
        self.namespaces = (self.user_id,) if self.user_id else ()

    def _get_user_id(self, config: RunnableConfig) -> Optional[str]:
        """Extract user ID from the runnable config metadata."""
        return config.get("metadata", {}).get("owner")

    async def search(self, query: str, offset: int = 0) -> list[SearchItem]:
        """Search the store for items matching the query."""
        if self.store is None:
            return []
        return await self.store.asearch(
            namespace_prefix=self.namespaces,
            query=query,
            limit=self.SEARCH_LIMIT,
            offset=offset,
        )

    async def get_user_profile(self) -> Optional[Item]:
        """Retrieve stored user profile, if any."""
        if self.store is None:
            return None
        return await self.store.aget(
            namespace=self.namespaces,
            key=self.STORE_PROFILE_KEY,
        )

    async def save_user_profile(self, profile: Dict[str, Any]):
        """Save or update the user profile in the store."""
        if self.store is None:
            return
        await self.store.aput(
            namespace=self.namespaces,
            key=self.STORE_PROFILE_KEY,
            value=profile,
        )