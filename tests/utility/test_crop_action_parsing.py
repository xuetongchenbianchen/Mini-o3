from pathlib import Path
import importlib.util

from PIL import Image
import pytest


# The crop parser does not need to import or start the vLLM engine.
path = Path(__file__).resolve().parents[2] / 'verl/workers/rollout/vllm_rollout/function_tools.py'
spec = importlib.util.spec_from_file_location('crop_tools', path)
crop_tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(crop_tools)


@pytest.mark.parametrize('payload', [
    '{"bbox_2d":[0.1,0.2,0.3,0.4],"source":"observation_2"}',
    '{\n "source": "observation_2",\n "bbox_2d": [0.1, 0.2, 0.3, 0.4]\n}',
])
def test_crop_schema_accepts_json_spacing_and_field_order(payload):
    response = '<think>Zoom the image.</think><grounding>' + payload + '</grounding>'
    action, match = crop_tools.parse_grounding_call(response)
    assert action == {'bbox_2d': [0.1, 0.2, 0.3, 0.4], 'source': 'observation_2'}
    for name in ('bbox', 'source'):
        start, end = match.span(name)
        assert response[start:end] == match[name]
    initial = Image.new('RGB', (200, 200))
    observation = Image.new('RGB', (100, 100))
    kind, (source, box) = crop_tools.prepare_grounding_inputs_multi_turn(
        [action], [initial, observation], [(200, 200), (100, 100)],
        use_relative_coordinates=True, observation_indices={2: 1},
    )
    assert kind == 'grounding' and source is observation and box == [10, 20, 30, 40]


def test_crop_rejects_nonfinite_coordinates_and_partial_source_names():
    with pytest.raises(ValueError, match='four finite coordinates'):
        crop_tools.parse_grounding_call('<grounding>{"bbox_2d":[0,0,1e999,1],"source":"original_image"}</grounding>')
    image = Image.new('RGB', (100, 100))
    with pytest.raises(ValueError, match='must be original_image'):
        crop_tools.prepare_grounding_inputs_multi_turn(
            [{'bbox_2d': [10, 20, 30, 40], 'source': 'observation_1_extra'}],
            [image, image], [(100, 100), (100, 100)],
        )
