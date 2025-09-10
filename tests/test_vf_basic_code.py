from environments.vf_basic_code.vf_basic_code import load_environment
from tests.conftest import MockAsyncOpenAI


def test_basic_code_env_scores_all_correct():
    env = load_environment()
    client = MockAsyncOpenAI()
    # Program mock client to return the correct answer for each prompt
    for row in env.get_eval_dataset():
        client.add_chat_response(row["prompt"], row["answer"])
    results = env.evaluate(client=client, model="mock-model")
    assert results.reward == [1.0] * len(results.reward)
