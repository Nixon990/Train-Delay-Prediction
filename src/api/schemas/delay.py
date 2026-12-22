from datetime import datetime
from pydantic import BaseModel, Field

class PredictRequest(BaseModel):
    run_id: str
    station: str
    as_of: datetime
    connection_departure: datetime | None = None
    min_transfer_min: float = Field(5, ge=0)
