from collections.abc import AsyncIterator

import pytest
from muninn.spec import DomainManifest
from ollama import AsyncClient

from butler.provider import ProviderManager
from butler.tools.geography import geography_provider
from butler.tools.time import time_provider
from butler.tools.weather import weather_provider


@pytest.fixture
async def provider_manager() -> ProviderManager:
    manager = ProviderManager([time_provider, weather_provider, geography_provider])
    await manager.refresh()
    return manager


@pytest.fixture
def domains(provider_manager: ProviderManager) -> list[DomainManifest]:
    return provider_manager.get_domains()


@pytest.fixture
async def ollama_client() -> AsyncIterator[AsyncClient]:
    async with AsyncClient() as client:
        yield client
