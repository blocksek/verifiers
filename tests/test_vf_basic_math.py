from environments.vf_basic_math.vf_basic_math import load_environment
from tests.conftest import MockAsyncOpenAI


def test_basic_math_env_scores_all_correct():
    env = load_environment()
    client = MockAsyncOpenAI()
    for row in env.get_eval_dataset():
        client.add_chat_response(row["prompt"], row["answer"])
    results = env.evaluate(client=client, model="mock-model")
    assert results.reward == [1.0] * len(results.reward)
