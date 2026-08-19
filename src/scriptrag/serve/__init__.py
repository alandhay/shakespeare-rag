"""A chat front end over the retrieval path.

Deliberately out of scope in the original brief, and added afterwards as a
separate concern: nothing under this package is imported by the indexing,
retrieval or evaluation paths, so the measured system is unchanged by its
presence.
"""

from scriptrag.serve.reading import QueryReading, Reading, read_query
from scriptrag.serve.service import Answer, AskService, Candidate, NotAnsweredError

__all__ = [
    "Answer",
    "AskService",
    "Candidate",
    "NotAnsweredError",
    "QueryReading",
    "Reading",
    "read_query",
]
