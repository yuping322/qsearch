"""QSearch data layer backed by quant-data-platform (qdata) + pre-qdata staging overlays."""

from qsearch.data.provider import (
    TUSHARE_TO_QDATA_DATASET,
    UNIVERSE_INDEX_CODES,
    DataProvider,
    QDataProvider,
)
from qsearch.data.staging import (
    DatasetOverlayStatus,
    DynamicFieldCatalog,
    StagingDataProvider,
    StagingOverlayReport,
)

__all__ = [
    "DataProvider",
    "DatasetOverlayStatus",
    "DynamicFieldCatalog",
    "QDataProvider",
    "StagingDataProvider",
    "StagingOverlayReport",
    "TUSHARE_TO_QDATA_DATASET",
    "UNIVERSE_INDEX_CODES",
]
