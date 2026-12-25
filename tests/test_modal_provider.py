import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAI

from src.agent import AgentManager
from src.config import APIConfig, DatasetConfig, MethodConfig, load_env_config
from utils.llm_client import (
    ModalClient,
    ModalModelNotReadyError,
    OpenAIClient,
    OpenAIModelReadinessGate,
    create_llm_client,
)


@pytest.mark.parametrize("think", [True, False, None])
def test_openai_think_is_optional_top_level_request_field(think):
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0,
            "model": "test-model", "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": "ok"}}],
        })

    client = object.__new__(OpenAIClient)
    client.model = "test-model"
    client.temperature = 0.0
    client.max_tokens = 16
    client.reasoning_effort = None
    client.nim_thinking_enabled = None
    client.nim_reasoning_budget = None
    client.think = think
    client.client = OpenAI(
        api_key="test", base_url="http://localhost/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    )

    assert client.chat([{"role": "user", "content": "hello"}]).content == "ok"
    if think is None:
        assert "think" not in requests[0]
    else:
        assert requests[0]["think"] is think
        assert requests[0]["extra_params"]["think"] is think
        assert (requests[0].get("reasoning_effort") == "none") is (think is False)


def test_agent_manager_forwards_think_per_model():
    method = MethodConfig.from_dict({
        "method_name": "memfolio", "method_type": "baseline",
        "model": {"provider": "openai", "think": False},
        "memorize_model": {"provider": "openai", "think": True},
    })
    manager = object.__new__(AgentManager)
    manager.method_config = method
    manager.dataset_config = DatasetConfig(dataset_name="medmemorybench")
    manager._api_config = APIConfig()
    manager._batch_api = False

    params = manager._build_agent_params("memfolio")

    assert params["llm_client_kwargs"]["think"] is False
    assert params["memory_llm_client_kwargs"]["think"] is True


def test_model_think_rejects_non_boolean_yaml_value():
    with pytest.raises(ValueError, match="model.think must be a boolean"):
        MethodConfig.from_dict({
            "method_name": "memfolio", "method_type": "baseline",
            "model": {"think": "false"},
        })


def test_modal_environment_configuration(tmp_path, monkeypatch):
    env_path = tmp_path / ".env"
    env_path.write_text(
        "MODAL_API_KEY=test-proxy-token\nMODAL_BASE_URL=https://modal.example/v1\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("MODAL_API_KEY", raising=False)
    monkeypatch.delenv("MODAL_PROXY_TOKEN", raising=False)
    monkeypatch.delenv("MODAL_BASE_URL", raising=False)

    config = load_env_config(env_path)

    assert config.modal_api_key == "test-proxy-token"
    assert config.modal_base_url == "https://modal.example/v1"


def test_modal_provider_factory_uses_modal_client(monkeypatch):
    monkeypatch.setenv("MODAL_API_KEY", "test-proxy-token")
    monkeypatch.setenv("MODAL_BASE_URL", "https://modal.example/v1")

    client = create_llm_client(provider="modal", model="served-model")

    assert isinstance(client, ModalClient)
    assert client.model == "served-model"
    assert client.client.api_key == "test-proxy-token"
    assert str(client.client.base_url) == "https://modal.example/v1/"


def test_modal_client_accepts_explicit_configuration(monkeypatch):
    monkeypatch.setenv("MODAL_API_KEY", "environment-key")
    monkeypatch.setenv("MODAL_BASE_URL", "https://environment.example/v1")

    client = ModalClient(
        model="served-model",
        api_key="explicit-key",
        base_url="https://explicit.example/v1",
    )

    assert client.client.api_key == "explicit-key"
    assert str(client.client.base_url) == "https://explicit.example/v1/"


def test_modal_client_uses_proxy_token_fallback(monkeypatch):
    monkeypatch.delenv("MODAL_API_KEY", raising=False)
    monkeypatch.setenv("MODAL_PROXY_TOKEN", "proxy-token")
    monkeypatch.setenv("MODAL_BASE_URL", "https://modal.example/v1")

    client = ModalClient(model="served-model")

    assert client.client.api_key == "proxy-token"


def test_modal_client_does_not_fall_back_to_openai_api_key(monkeypatch):
    monkeypatch.delenv("MODAL_API_KEY", raising=False)
    monkeypatch.delenv("MODAL_PROXY_TOKEN", raising=False)
    monkeypatch.setenv("MODAL_BASE_URL", "https://modal.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-key")

    with pytest.raises(ValueError, match="MODAL_API_KEY or MODAL_PROXY_TOKEN"):
        ModalClient(model="served-model")


def test_modal_client_does_not_fall_back_to_openai_base_url(monkeypatch):
    monkeypatch.setenv("MODAL_API_KEY", "modal-key")
    monkeypatch.delenv("MODAL_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai.example/v1")

    with pytest.raises(ValueError, match="MODAL_BASE_URL"):
        ModalClient(model="served-model")


def test_agent_manager_forwards_modal_configuration():
    method_config = MethodConfig.from_dict({
        "method_name": "memfolio",
        "method_type": "baseline",
        "model": {"provider": "modal", "name": "served-model"},
    })
    manager = object.__new__(AgentManager)
    manager.method_config = method_config
    manager.dataset_config = DatasetConfig(dataset_name="medmemorybench")
    manager._api_config = APIConfig(
        modal_api_key="modal-token",
        modal_base_url="https://modal.example/v1",
    )
    manager._batch_api = False
    manager._batch_gcs_uri = None
    manager._batch_wait = False
    manager._batch_manifest_dir = None
    manager._batch_config_hash = ""
    manager._batch_progress_callback = None

    params = manager._build_agent_params("memfolio")

    assert params["provider"] == "modal"
    assert params["api_key"] == "modal-token"
    assert params["base_url"] == "https://modal.example/v1"


def test_modal_readiness_waits_for_requested_model(monkeypatch):
    responses = [
        SimpleNamespace(data=[SimpleNamespace(id="old-model")]),
        SimpleNamespace(data=[SimpleNamespace(id="served-model")]),
    ]
    models = SimpleNamespace(list=lambda: responses.pop(0))
    gate = OpenAIModelReadinessGate(SimpleNamespace(models=models), "served-model")
    monkeypatch.setattr("utils.llm_client.time.sleep", lambda _: None)

    gate.wait()

    assert gate._ready is True
    assert responses == []


def test_modal_readiness_timeout_reports_available_models(monkeypatch):
    models = SimpleNamespace(
        list=lambda: SimpleNamespace(data=[SimpleNamespace(id="old-model")])
    )
    gate = OpenAIModelReadinessGate(SimpleNamespace(models=models), "served-model")
    monkeypatch.setenv("MODAL_READY_TIMEOUT_SECONDS", "0")

    try:
        gate.wait()
    except ModalModelNotReadyError as exc:
        message = str(exc)
    else:
        raise AssertionError("Expected readiness timeout")

    assert "served-model" in message
    assert "old-model" in message


class _HTTPStatusError(Exception):
    def __init__(self, status_code):
        self.status_code = status_code
        super().__init__(f"response status {status_code}")


def test_modal_readiness_retries_transient_503_then_succeeds(monkeypatch):
    responses = iter([
        _HTTPStatusError(503),
        SimpleNamespace(data=[SimpleNamespace(id="served-model")]),
    ])

    def list_models():
        result = next(responses)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr("utils.llm_client.time.sleep", lambda _: None)
    gate = OpenAIModelReadinessGate(
        SimpleNamespace(models=SimpleNamespace(list=list_models)), "served-model"
    )

    gate.wait()

    assert gate._ready is True


@pytest.mark.parametrize("status_code", [401, 403, 404])
def test_modal_readiness_fails_immediately_on_permanent_http_error(
    monkeypatch, status_code
):
    calls = []

    def list_models():
        calls.append(True)
        raise _HTTPStatusError(status_code)

    monkeypatch.setenv("MODAL_READY_TIMEOUT_SECONDS", "1200")
    gate = OpenAIModelReadinessGate(
        SimpleNamespace(models=SimpleNamespace(list=list_models)), "served-model"
    )

    with pytest.raises(ModalModelNotReadyError, match=f"HTTP {status_code}") as exc:
        gate.wait()

    assert "served-model" in str(exc.value)
    assert len(calls) == 1


def test_modal_startup_warmup_uses_served_model_name():
    script_path = Path(__file__).parents[1] / "scripts" / "modal_vllm_server.py"
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    warmup_call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_warmup"
    )

    assert len(warmup_call.args) == 1
    assert isinstance(warmup_call.args[0], ast.Name)
    assert warmup_call.args[0].id == "served_model_name"


def _load_server_method(script_path, method_name):
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    server_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Server"
    )
    method = next(
        node for node in server_class.body
        if isinstance(node, ast.FunctionDef) and node.name == method_name
    )
    method.decorator_list = []
    namespace = {}
    module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    exec(compile(module, str(script_path), "exec"), namespace)
    return namespace[method_name]


def test_modal_server_detects_qwen35_checkpoint_and_served_names():
    script_path = Path(__file__).parents[1] / "scripts" / "modal_vllm_server.py"
    is_qwen35_model = _load_server_method(script_path, "_is_qwen35_model")

    assert is_qwen35_model("Qwen/Qwen3.5-9B") is True
    assert is_qwen35_model("sanskar003/Qwen3.5-9B-AWQ") is True
    assert is_qwen35_model("Qwen/Qwen3.8-9B") is False


def test_modal_start_builds_qwen35_awq_text_only_command(monkeypatch):
    script_path = Path(__file__).parents[1] / "scripts" / "modal_vllm_server.py"
    monkeypatch.setenv("MODAL_VLLM_MODEL", "sanskar003/Qwen3.5-9B-AWQ")
    monkeypatch.setenv("MODAL_VLLM_SERVED_MODEL", "Qwen/Qwen3.5-9B")
    monkeypatch.setenv("MODAL_VLLM_MAX_MODEL_LEN", "32768")
    monkeypatch.setenv("MODAL_VLLM_QUANTIZATION", "compressed-tensors")
    monkeypatch.setenv("MODAL_VLLM_DTYPE", "float16")
    monkeypatch.setenv("MODAL_VLLM_TEXT_ONLY", "true")
    monkeypatch.setenv("MODAL_VLLM_GPU_MEMORY_UTILIZATION", "0.9")
    command_capture = {}
    warmup_models = []

    class _Thread:
        def __init__(self, **_kwargs):
            pass

        def start(self):
            pass

    namespace = {
        "os": os,
        "PORT": 8000,
        "subprocess": SimpleNamespace(
            Popen=lambda command: command_capture.update(command=command) or object()
        ),
        "threading": SimpleNamespace(Thread=_Thread),
        "_release_deploy_start_pin": lambda: None,
    }
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    server_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Server"
    )
    start_node = next(
        node for node in server_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "start"
    )
    start_node.decorator_list = []
    module = ast.fix_missing_locations(ast.Module(body=[start_node], type_ignores=[]))
    exec(compile(module, str(script_path), "exec"), namespace)
    server = SimpleNamespace(
        _is_qwen35_model=lambda model_id: "qwen3.5" in model_id.lower(),
        _wait_until_ready=lambda: None,
        _warmup=warmup_models.append,
    )

    namespace["start"](server)
    command = command_capture["command"]

    assert command[:5] == [
        "vllm", "serve", "sanskar003/Qwen3.5-9B-AWQ",
        "--served-model-name", "Qwen/Qwen3.5-9B",
    ]
    assert command[command.index("--max-model-len") + 1] == "32768"
    assert command[command.index("--quantization") + 1] == "compressed-tensors"
    assert command[command.index("--dtype") + 1] == "float16"
    assert "--language-model-only" in command
    assert command[command.index("--reasoning-parser") + 1] == "qwen3"
    assert "--enable-auto-tool-choice" in command
    assert command[command.index("--tool-call-parser") + 1] == "qwen3_coder"
    assert command[command.index("--gpu-memory-utilization") + 1] == "0.9"
    assert "--mm-encoder-tp-mode" not in command
    assert "--tensor-parallel-size" not in command
    assert warmup_models == ["Qwen/Qwen3.5-9B"]


def test_modal_profile_routes_query_and_memorize_to_modal():
    model = {"provider": "modal", "name": "Qwen/Qwen3.5-9B"}
    config = MethodConfig.from_dict({
        "method_name": "memfolio",
        "method_type": "agentic_memory",
        "memorize_model": model,
        "query_model": model,
        "judge_model": {"provider": "openrouter", "name": "openai/gpt-4o-mini"},
    })
    assert config.model.provider == config.memorize_model.provider == "modal"
    assert config.model.name == config.memorize_model.name == model["name"]
    assert config.judge_model.provider == "openrouter"
    assert config.judge_model.name == "openai/gpt-4o-mini"


def test_modal_deployment_releases_startup_pin_after_ready_idle_window():
    script_path = Path(__file__).parents[1] / "scripts" / "modal_vllm_server.py"
    tree = ast.parse(script_path.read_text(encoding="utf-8"))

    scaledown_window = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name)
            and target.id == "SCALEDOWN_WINDOW_SECONDS"
            for target in node.targets
        )
    )
    assert isinstance(scaledown_window, ast.Call)
    getenv_call = scaledown_window.args[0]
    assert isinstance(getenv_call, ast.Call)
    assert [argument.value for argument in getenv_call.args] == [
        "MODAL_VLLM_SCALEDOWN_WINDOW_SECONDS",
        "300",
    ]

    server_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Server"
    )
    server_decorator = next(
        decorator
        for decorator in server_class.decorator_list
        if isinstance(decorator, ast.Call)
        and isinstance(decorator.func, ast.Attribute)
        and decorator.func.attr == "server"
    )
    min_containers = next(
        item for item in server_decorator.keywords if item.arg == "min_containers"
    )
    assert isinstance(min_containers.value, ast.Constant)
    assert min_containers.value.value == 1

    release_function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_release_deploy_start_pin"
    )
    release_calls = [
        node for node in ast.walk(release_function) if isinstance(node, ast.Call)
    ]
    sleep_call = next(
        call
        for call in release_calls
        if isinstance(call.func, ast.Attribute) and call.func.attr == "sleep"
    )
    assert isinstance(sleep_call.args[0], ast.Name)
    assert sleep_call.args[0].id == "SCALEDOWN_WINDOW_SECONDS"

    update_call = next(
        call
        for call in release_calls
        if isinstance(call.func, ast.Attribute)
        and call.func.attr == "update_autoscaler"
    )
    released_minimum = next(
        item for item in update_call.keywords if item.arg == "min_containers"
    )
    assert isinstance(released_minimum.value, ast.Constant)
    assert released_minimum.value.value == 0

    start_method = next(
        node
        for node in server_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "start"
    )
    start_calls = [
        node for node in ast.walk(start_method) if isinstance(node, ast.Call)
    ]
    warmup_call = next(
        call
        for call in start_calls
        if isinstance(call.func, ast.Attribute) and call.func.attr == "_warmup"
    )
    thread_call = next(
        call
        for call in start_calls
        if isinstance(call.func, ast.Attribute) and call.func.attr == "start"
    )
    assert warmup_call.lineno < thread_call.lineno


def test_modal_deployment_loads_repository_env_before_configuration():
    script_path = Path(__file__).parents[1] / "scripts" / "modal_vllm_server.py"
    tree = ast.parse(script_path.read_text(encoding="utf-8"))

    loader = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_load_local_env"
    )
    loader_calls = [
        node for node in ast.walk(loader) if isinstance(node, ast.Call)
    ]
    is_local_call = next(
        call
        for call in loader_calls
        if isinstance(call.func, ast.Attribute) and call.func.attr == "is_local"
    )
    load_dotenv_call = next(
        call
        for call in loader_calls
        if isinstance(call.func, ast.Name) and call.func.id == "load_dotenv"
    )
    assert is_local_call.lineno < load_dotenv_call.lineno
    override = next(
        keyword for keyword in load_dotenv_call.keywords if keyword.arg == "override"
    )
    assert isinstance(override.value, ast.Constant)
    assert override.value.value is False

    loader_invocation = next(
        node
        for node in tree.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "_load_local_env"
    )
    app_name_assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "APP_NAME"
            for target in node.targets
        )
    )
    assert loader_invocation.lineno < app_name_assignment.lineno


def test_modal_deployment_injects_hf_token_as_runtime_secret():
    script_path = Path(__file__).parents[1] / "scripts" / "modal_vllm_server.py"
    tree = ast.parse(script_path.read_text(encoding="utf-8"))

    hf_token_assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "HF_TOKEN"
            for target in node.targets
        )
    )
    assert isinstance(hf_token_assignment.value, ast.Call)
    assert isinstance(hf_token_assignment.value.func, ast.Attribute)
    assert hf_token_assignment.value.func.attr == "strip"

    secret_assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "server_secrets"
            for target in node.targets
        )
    )
    secret_calls = [
        node
        for node in ast.walk(secret_assignment)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "from_dict"
    ]
    assert len(secret_calls) == 1
    secret_mapping = secret_calls[0].args[0]
    assert isinstance(secret_mapping, ast.Dict)
    assert secret_mapping.keys[0].value == "HF_TOKEN"
    assert isinstance(secret_mapping.values[0], ast.Name)
    assert secret_mapping.values[0].id == "HF_TOKEN"

    server_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Server"
    )
    server_decorator = next(
        decorator
        for decorator in server_class.decorator_list
        if isinstance(decorator, ast.Call)
        and isinstance(decorator.func, ast.Attribute)
        and decorator.func.attr == "server"
    )
    secrets_keyword = next(
        keyword for keyword in server_decorator.keywords if keyword.arg == "secrets"
    )
    assert isinstance(secrets_keyword.value, ast.Name)
    assert secrets_keyword.value.id == "server_secrets"

    image_assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "image"
            for target in node.targets
        )
    )
    image_env_call = next(
        node
        for node in ast.walk(image_assignment)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "env"
    )
    image_env = image_env_call.args[0]
    assert isinstance(image_env, ast.Dict)
    image_env_keys = {
        key.value for key in image_env.keys if isinstance(key, ast.Constant)
    }
    assert "HF_TOKEN" not in image_env_keys
    assert {
        "MODAL_VLLM_QUANTIZATION",
        "MODAL_VLLM_DTYPE",
        "MODAL_VLLM_TEXT_ONLY",
    } <= image_env_keys

    install_call = next(
        node
        for node in ast.walk(image_assignment)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "uv_pip_install"
    )
    assert [argument.value for argument in install_call.args] == ["vllm==0.30.0"]
