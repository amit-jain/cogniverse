# Multi-Agent System Testing Guide

**Last Updated:** 2025-11-13

This directory contains comprehensive tests for the **cogniverse-agents** package (Implementation Layer) in the 10-package layered architecture. Tests validate multi-agent routing, DSPy 3.0 optimization with GEPA, multi-modal search (video, audio, images, documents, text, dataframes), and A2A protocol communication across three testing layers: unit, integration, and end-to-end (e2e).

## 10-Package Architecture Context

**cogniverse-agents** (Implementation Layer) depends on:
- **Foundation**: cogniverse-sdk (interfaces), cogniverse-foundation (config)
- **Core**: cogniverse-core (base agents, registries, Mem0 memory), cogniverse-evaluation (metrics)

Tests validate proper usage of layer dependencies and multi-modal processing across all content types.

## Testing Architecture

### Test Structure
```
tests/agents/
├── unit/                    # Unit tests - fast, isolated, mocked
├── integration/             # Integration tests - component interactions
├── e2e/                     # End-to-end settings (test_config.py)
└── README.md               # This documentation
```

### Testing Philosophy

1. **Unit Tests**: Fast, isolated tests with comprehensive mocking
2. **Integration Tests**: Test component interactions with selective mocking
3. **E2E Tests**: Real system tests against the `cogniverse-e2e` cluster (`tests/e2e/`)

## Unit Tests (`tests/agents/unit/`)

### Purpose
Test individual agent components in isolation with full mocking of external dependencies.

### Key Features
- **Fast execution** (< 1 second per test)
- **Complete mocking** of external services
- **High coverage** of core logic
- **Deterministic results**

### Test Files

#### `test_gateway_agent.py`
Tests the central GatewayAgent functionality:
```python
class TestGatewayAgent:
    def test_analyze_and_route_video_query(self)
    def test_route_to_video_search_agent(self)
    def test_route_to_summarizer_agent(self)
    def test_route_to_detailed_report_agent(self)
    def test_unsupported_query_type(self)
```

#### `test_a2a_gateway_agent.py`
Tests A2A (Agent-to-Agent) communication protocol:
```python
class TestA2AGatewayAgent:
    def test_send_to_agent_success(self)
    def test_send_to_agent_http_error(self)
    def test_send_to_agent_connection_error(self)

class TestA2AGatewayAgentIntegration:
    def test_video_search_routing_integration(self)
    def test_summarizer_routing_integration(self)
```

#### `test_video_search_agent.py`
Tests video search capabilities with VLM integration:
```python
class TestVideoProcessor:
    def test_extract_frames_and_encode(self)
    def test_extract_frames_error_handling(self)

class TestVideoSearchAgent:
    def test_analyze_visual_content(self)
    def test_search_videos(self)
    def test_process_search_request(self)
```

#### `test_query_analysis_tool_v3.py`
Tests query analysis and routing decisions:
```python
class TestQueryAnalysisToolV3:
    def test_analyzer_initialization_default(self)
    def test_analyze_simple_query(self)
    def test_analyze_complex_query(self)
    def test_routing_decision_logic(self)
```

#### `test_dspy_integration.py`
Tests DSPy optimization integration:
```python
class TestDSPyIntegrationMixin:
    def test_mixin_initialization(self)
    def test_prompt_optimization(self)

class TestDSPyAgentIntegration:
    def test_gateway_agent_dspy_integration(self)
    def test_summarizer_agent_dspy_integration(self)
```

### Running Unit Tests

**All agent tests require the UV workspace:**

```bash
# Run all unit tests with UV workspace
uv run pytest tests/agents/unit/ -m unit -v

# Run specific test file
uv run python -m pytest tests/agents/unit/test_gateway_agent.py -v

# Run with coverage (UV workspace packages)
uv run pytest tests/agents/unit/ -v --cov=libs/agents/cogniverse_agents --cov-report=term-missing --cov-report=html
```

## Integration Tests (`tests/agents/integration/`)

### Purpose
Test interactions between components with selective mocking of external services.

### Key Features
- **Component interaction testing**
- **Selective mocking** (mock external APIs, keep internal logic)
- **Moderate execution time** (1-10 seconds per test)
- **Real agent communication patterns**

### Test Files

#### `test_specialized_agents_integration.py`
Tests specialized agents (SummarizerAgent, DetailedReportAgent) with OpenAI-compatible APIs:
```python
class TestSummarizerAgentIntegration:
    def test_generate_summary_with_openai_api(self)
    def test_analyze_visual_content_enabled(self)
    def test_process_request_full_pipeline(self)

class TestDetailedReportAgentIntegration:
    def test_generate_report_with_openai_api(self)
    def test_process_video_results(self)
    def test_generate_report_edge_cases(self)
```

#### `test_gateway_agent_integration.py`
Tests routing agent with FastAPI integration:
```python
class TestGatewayAgentFastAPIIntegration:
    def test_agent_card_endpoint(self)
    def test_send_task_endpoint(self)
    def test_health_check_endpoint(self)
```

#### `test_dspy_optimization_integration.py`
Tests DSPy optimization pipeline with mocked teleprompters:
```python
class TestDSPyOptimizerIntegration:
    def test_pipeline_optimization_with_mocked_teleprompter(self)
    def test_optimizer_with_local_llm(self)
    def test_module_optimization_with_training_data(self)
```

### Running Integration Tests
```bash
# Run all integration tests
timeout 300 uv run python -m pytest tests/agents/integration/ -v

# Run specific integration test
timeout 120 uv run python -m pytest tests/agents/integration/test_gateway_agent_integration.py -v

# Run with markers
uv run python -m pytest tests/agents/integration/ -m integration -v
```

## End-to-End Settings (`tests/agents/e2e/`)

`tests/agents/e2e/test_config.py` holds env-driven settings (`E2E_CONFIG`,
`MODEL_CONFIGS`, `is_service_available`); the directory has no test module.
Agent tests that call a real LM live in `tests/agents/integration/`, carry the
`requires_lm` marker, and get the LM from the `cogniverse-e2e` cluster (see
"Model endpoints" in `docs/testing/TESTING_GUIDE.md`). Full-stack end-to-end
tests live in `tests/e2e/`.

## Test Markers and Configuration

### Pytest Markers
```ini
# pytest.ini
[tool:pytest]
markers =
    unit: Unit tests (fast, mocked)
    integration: Integration tests (moderate, selective mocking)
    e2e: End-to-end tests (slow, real services)
    timeout: Tests with custom timeout requirements
```

### Running by Markers
```bash
# Run only unit tests
uv run python -m pytest -m unit tests/agents/

# Run integration and e2e tests
uv run python -m pytest -m "integration or e2e" tests/agents/

# Run all tests except e2e
uv run python -m pytest -m "not e2e" tests/agents/
```

## CI/CD Integration

### GitHub Actions Configuration
The tests are integrated into CI with different strategies:

#### Unit Tests (Always Run)
```yaml
- name: Run Unit Tests
  run: |
    uv run python -m pytest tests/agents/unit/ \
      --cov=src/app/agents --cov-report=xml -v
```

#### Integration Tests (Run with Docker services)
```yaml
- name: Run Integration Tests
  run: |
    timeout 600 uv run python -m pytest tests/agents/integration/ -v
```

## Performance Benchmarks

### Test Execution Times
- **Unit Tests**: ~30 seconds (38 tests)
- **Integration Tests**: ~2-5 minutes (depends on API responses)
- **E2E Tests**: ~5-15 minutes (depends on model loading)

### Coverage Goals
- **Unit Tests**: >95% line coverage
- **Integration Tests**: Critical path coverage
- **E2E Tests**: User workflow coverage

## Troubleshooting

### Common Issues

#### DSPy Configuration Issues
```bash
# Check DSPy async context
import dspy
with dspy.context(lm=your_lm):
    # Your DSPy operations
```

### Debug Mode
```bash
# Enable verbose logging
PYTHONPATH=. uv run python -c "
import logging
logging.basicConfig(level=logging.DEBUG)
# Run specific test
"
```

## Best Practices

### Writing Unit Tests
1. **Mock external dependencies** completely
2. **Test edge cases** and error conditions
3. **Keep tests fast** (< 1 second each)
4. **Use descriptive test names**
5. **Follow AAA pattern** (Arrange, Act, Assert)

### Writing Integration Tests
1. **Test component boundaries**
2. **Mock external APIs** but keep internal logic
3. **Test realistic scenarios**
4. **Handle async operations properly**
5. **Use appropriate timeouts**

### Writing E2E Tests
1. **Check service availability** before testing
2. **Use graceful degradation** (skip if service unavailable)
3. **Test complete user workflows**
4. **Include performance assertions**
5. **Clean up resources** after tests

### Test Data Management
1. **Use fixtures** for common test data
2. **Isolate test environments**
3. **Clean up after tests**
4. **Use deterministic test data**
5. **Document test scenarios**

## Contributing

### Adding New Tests
1. **Choose appropriate test level** (unit/integration/e2e)
2. **Follow existing patterns** and naming conventions
3. **Add proper documentation** and comments
4. **Include error cases** and edge conditions
5. **Update this README** if adding new test categories

### Test Review Checklist
- [ ] Tests are in correct directory (unit/integration/e2e)
- [ ] Appropriate mocking strategy used
- [ ] Error cases covered
- [ ] Performance considerations addressed
- [ ] Documentation updated
- [ ] CI integration considered

---

For more information about the multi-agent system itself, see [src/app/agents/README.md](../../src/app/agents/README.md).