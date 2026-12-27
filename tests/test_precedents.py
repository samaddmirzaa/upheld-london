"""Checks that a search returns the right cases, each with its own details."""
import pandas as pd

from upheld.precedents import build_index, search


def test_search_returns_the_matching_cases_with_their_own_payments():
    cases = pd.DataFrame({
        'case_id': ['1', '2', '3', '4'],
        'facts': ['The leak came through the ceiling.', 'The neighbour played loud music at night.',
                  'The leak came from the roof.', 'The neighbour was loud and the dog barked at night.'],
        'compensation': [100, 200, 300, 400]})
    result = search('My neighbour is loud at night', build_index(cases), k=2)
    assert dict(zip(result['case_id'], result['compensation'])) == {'2': 200, '4': 400}