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
        self.refresh()

    def refresh(self) -> None:
        active_tool_providers: dict[tuple[str, str], ToolProvider] = {}
        active_manifest: dict[str, DomainManifest] = {}

        for provider in self._raw_providers:
            if not provider.is_available():
                continue

            manifest = provider.get_manifest()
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

    def execute(self, domain: str, request: ToolRequest) -> ToolResponse:
        route_key = self._get_route_key(domain, request.tool_name)
        provider = self._tool_providers.get(route_key)
        if provider is None:
            return ToolResponse(
                success=False,
                error=f"Tool '{request.tool_name}' in domain '{domain}' is unknown or unavailable.",
            )
        return provider.execute(request)

    def add_provider(self, provider: ToolProvider, auto_refresh: bool = True) -> None:
        self._raw_providers.append(provider)
        if auto_refresh:
            self.refresh()

    @staticmethod
    def _get_route_key(domain: str, tool_name: str) -> tuple[str, str]:
        return (domain.strip().lower(), tool_name.strip().lower())
