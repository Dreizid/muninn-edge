import asyncio

from muninn.spec import (
    DomainManifest,
    ToolDefinition,
    ToolProvider,
    ToolRequest,
    ToolResponse,
)


class ProviderManager:
    def __init__(self, providers: list[ToolProvider]) -> None:
        self._raw_providers = providers
        self._tool_providers: dict[tuple[str, str], ToolProvider] = {}
        self._manifest: dict[str, DomainManifest] = {}

    async def refresh(self) -> None:
        active_tool_providers: dict[tuple[str, str], ToolProvider] = {}
        active_manifest: dict[str, DomainManifest] = {}

        availability_flags = await asyncio.gather(
            *(p.is_available() for p in self._raw_providers)
        )
        available_providers = [
            p for p, is_up in zip(self._raw_providers, availability_flags) if is_up
        ]
        manifests = await asyncio.gather(
            *(p.get_manifest() for p in available_providers)
        )

        for provider, manifest in zip(available_providers, manifests):
            domain = manifest.name

            for tool in manifest.tools:
                route_key = self._get_route_key(domain, tool.name)
                if route_key in active_tool_providers:
                    raise ValueError(
                        f"Duplicate tool '{tool.name}' registered in domain '{domain}'"
                    )
                active_tool_providers[route_key] = provider
            if domain not in active_manifest:
                active_manifest[domain] = manifest
            else:
                raise ValueError(f"Duplicate domain registered: {domain}")

        self._tool_providers = active_tool_providers
        self._manifest = active_manifest

    def get_domains(self) -> list[DomainManifest]:
        return list(self._manifest.values())

    def get_tools(self, domain: str) -> list[ToolDefinition]:
        manifest = self._manifest.get(domain.lower().strip())
        return manifest.tools if manifest else []

    async def execute(self, domain: str, request: ToolRequest) -> ToolResponse:
        route_key = self._get_route_key(domain, request.tool_name)
        provider = self._tool_providers.get(route_key)
        if provider is None:
            return ToolResponse(
                success=False,
                error=f"Tool '{request.tool_name}' in domain '{domain}' is unknown or unavailable.",
            )
        return await provider.execute(request)

    async def add_provider(
        self, provider: ToolProvider, auto_refresh: bool = True
    ) -> None:
        self._raw_providers.append(provider)
        if auto_refresh:
            await self.refresh()

    @staticmethod
    def _get_route_key(domain: str, tool_name: str) -> tuple[str, str]:
        return (domain.strip().lower(), tool_name.strip().lower())
