import verifiers as vf
from datasets import Dataset


QUESTION_ANSWERS = [
    ("2 + 2", "4"),
    ("5 * 6", "30"),
    ("10 - 3", "7"),
]


def load_environment() -> vf.Environment:
    """Load a tiny environment that checks simple arithmetic problems."""
    data = []
    for expr, answer in QUESTION_ANSWERS:
        prompt = f"What is {expr}?"
        data.append(
            {
                "prompt": [{"role": "user", "content": prompt}],
                "answer": answer,
                "task": "basic-math",
            }
        )
    eval_dataset = Dataset.from_list(data)
    parser = vf.Parser()

    def exact_match_reward_func(parser, completion, answer, **kwargs) -> float:
        response = parser.parse_answer(completion) or ""
        return 1.0 if response.strip() == answer else 0.0

    rubric = vf.Rubric(parser=parser, funcs=[exact_match_reward_func])
    return vf.SingleTurnEnv(eval_dataset=eval_dataset, parser=parser, rubric=rubric)
