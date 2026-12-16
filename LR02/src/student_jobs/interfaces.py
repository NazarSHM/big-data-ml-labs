"""Use the course interfaces when the package is installed in MapReduceLab."""
from importlib.util import find_spec

if find_spec("src.core") is not None:
    from src.core.job.mapper import Mapper
    from src.core.job.reducer import Reducer
else:
    class Mapper:
        def map(self, record, emit):
            raise NotImplementedError

    class Reducer:
        def reduce(self, key, values, emit):
            raise NotImplementedError
