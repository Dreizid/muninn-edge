import pytest
from muninn.spec import (
    DomainManifest,
    LocalDomainProvider,
    ToolDefinition,
    ToolProvider,
    ToolRequest,
    ToolResponse,
)
from pydantic import BaseModel

from butler.provider import ProviderManager


class EchoArgs(BaseModel):
    message: str


class ToggleProvider(ToolProvider):
    """Test provider with controllable availability and manifest."""

    def __init__(
        self,
        domain: str,
        tools: list[ToolDefinition],
        available: bool = True,
    ) -> None:
        self._domain = domain
        self._tools = tools
        self.available = available
        self.executed: list[ToolRequest] = []

    async def get_manifest(self) -> DomainManifest:
        return DomainManifest(
            name=self._domain,
            description=f"Test domain {self._domain}",
            tools=self._tools,
        )

    async def execute(self, request: ToolRequest) -> ToolResponse:
        self.executed.append(request)
        return ToolResponse(
            result={"echo": request.args},
            context_prompt=f"Executed {request.tool_name}",
            success=True,
        )

    async def is_available(self) -> bool:
        return self.available


def _make_local_provider(domain: str, tool_name: str = "echo") -> LocalDomainProvider:
    provider = LocalDomainProvider(domain=domain, description=f"{domain} description")

    async def _handler(call: EchoArgs) -> ToolResponse:
        return ToolResponse(
            result={"message": call.message},
            context_prompt=f"Echo: {call.message}",
            success=True,
        )

    provider.register(
        name=tool_name,
        description="Echoes a message.",
        arg_schema=EchoArgs,
        handler=_handler,
    )
    return provider


async def test_registers_only_available_providers() -> None:
    active = _make_local_provider("ALPHA")
    offline = ToggleProvider(
        domain="BETA",
        tools=[ToolDefinition(name="ping", description="Ping", arg_schema={})],
        available=False,
    )

    manager = ProviderManager([active, offline])
    await manager.refresh()

    domain_names = [m.name for m in manager.get_domains()]
    assert domain_names == ["alpha"]
    assert [t.name for t in manager.get_tools("alpha")] == ["echo"]


async def test_get_tools_is_case_and_whitespace_insensitive() -> None:
    manager = ProviderManager([_make_local_provider("ALPHA")])
    await manager.refresh()

    tools = manager.get_tools("  ALPHA  ")
    assert len(tools) == 1
    assert tools[0].name == "echo"


async def test_get_tools_returns_empty_for_unknown_domain() -> None:
    manager = ProviderManager([_make_local_provider("ALPHA")])
    await manager.refresh()

    assert manager.get_tools("missing") == []


async def test_execute_routes_case_insensitively() -> None:
    manager = ProviderManager([_make_local_provider("ALPHA", tool_name="echo")])
    await manager.refresh()

    response = await manager.execute(
        " ALPHA ", ToolRequest(tool_name="echo", args={"message": "hello"})
    )

    assert response.success is True
    assert response.result == {"message": "hello"}
    assert response.context_prompt == "Echo: hello"


async def test_execute_returns_error_for_unknown_domain_or_tool() -> None:
    manager = ProviderManager([_make_local_provider("ALPHA", tool_name="echo")])
    await manager.refresh()

    unknown_tool_resp = await manager.execute(
        "alpha", ToolRequest(tool_name="does_not_exist", args={})
    )
    assert unknown_tool_resp.success is False
    assert unknown_tool_resp.error is not None
    assert "does_not_exist" in unknown_tool_resp.error

    unknown_domain_resp = await manager.execute(
        "missing", ToolRequest(tool_name="echo", args={"message": "hi"})
    )
    assert unknown_domain_resp.success is False
    assert unknown_domain_resp.error is not None
    assert "missing" in unknown_domain_resp.error


async def test_duplicate_domain_raises_value_error() -> None:
    first = _make_local_provider("ALPHA", tool_name="tool_one")
    second = _make_local_provider("alpha", tool_name="tool_two")

    manager = ProviderManager([first, second])
    with pytest.raises(ValueError, match="Duplicate domain"):
        await manager.refresh()


async def test_duplicate_tool_in_domain_raises_value_error() -> None:
    dup_provider = ToggleProvider(
        domain="ALPHA",
        tools=[
            ToolDefinition(name="dup_tool", description="First", arg_schema={}),
            ToolDefinition(name="DUP_TOOL", description="Second", arg_schema={}),
        ],
    )

    manager = ProviderManager([dup_provider])
    with pytest.raises(ValueError, match="Duplicate tool"):
        await manager.refresh()


async def test_add_provider_auto_refresh_and_deferred_refresh() -> None:
    manager = ProviderManager([])
    assert manager.get_domains() == []

    first = _make_local_provider("ALPHA")
    await manager.add_provider(first, auto_refresh=True)
    assert [m.name for m in manager.get_domains()] == ["alpha"]

    second = _make_local_provider("BETA")
    await manager.add_provider(second, auto_refresh=False)
    assert [m.name for m in manager.get_domains()] == ["alpha"]

    await manager.refresh()
    assert [m.name for m in manager.get_domains()] == ["alpha", "beta"]


async def test_refresh_updates_availability_changes() -> None:
    provider = ToggleProvider(
        domain="HOMELAB",
        tools=[ToolDefinition(name="toggle_lights", description="Toggle", arg_schema={})],
        available=False,
    )
    manager = ProviderManager([provider])
    await manager.refresh()
    assert manager.get_domains() == []

    provider.available = True
    await manager.refresh()
    assert [m.name for m in manager.get_domains()] == ["homelab"]

    ok_resp = await manager.execute(
        "homelab", ToolRequest(tool_name="toggle_lights", args={})
    )
    assert ok_resp.success is True

    provider.available = False
    await manager.refresh()
    assert manager.get_domains() == []
    err_resp = await manager.execute(
        "homelab", ToolRequest(tool_name="toggle_lights", args={})
    )
    assert err_resp.success is False
