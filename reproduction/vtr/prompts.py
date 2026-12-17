SYSTEM = 'You are a careful mathematical reasoning assistant. Follow the requested output format.'
SOLVE = 'Solve the problem concisely. Show essential calculations. End with FINAL: followed only by the numeric answer.\n\nProblem: {question}'
CRITIQUE = 'Check the proposed solution for mathematical or logical errors. Give a concise critique, without inventing a reference answer.\n\nProblem: {question}\n\nProposed solution:\n{draft}'
REWRITE = 'Revise the solution using the critique. Solve concisely and end with FINAL: followed only by the numeric answer.\n\nProblem: {question}\n\nPrevious solution:\n{draft}\n\nCritique:\n{critique}'
STEP = 'Extend this partial solution with one concise reasoning step (at most two sentences). Do not give a final answer yet.\n\nProblem: {question}\n\nPartial solution:\n{path}'
SCORE = 'Rate the mathematical soundness of the partial solution below. Use only the problem and the shown reasoning. Output exactly one digit: 0 = incorrect, 1 = doubtful, 2 = plausible, 3 = sound.\n\nProblem: {question}\n\nPartial solution:\n{path}\n\nRating:'
COMPLETE = 'Complete the partial solution concisely. You may correct it if needed. End with FINAL: followed only by the numeric answer.\n\nProblem: {question}\n\nPartial solution:\n{path}'


def messages(user):
    return [{'role':'system','content':SYSTEM},{'role':'user','content':user}]
