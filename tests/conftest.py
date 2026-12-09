import pytest
from muninn.spec import DomainManifest

from butler.provider import ProviderManager
from butler.tools.geography import geography_provider
from butler.tools.time import time_provider
from butler.tools.weather import weather_provider


@pytest.fixture
def provider_manager() -> ProviderManager:
    return ProviderManager([time_provider, weather_provider, geography_provider])


@pytest.fixture
def domains(provider_manager: ProviderManager) -> list[DomainManifest]:
    return provider_manager.get_domains()
