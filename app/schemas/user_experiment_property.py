"""User Experiment Property Schema"""
from typing import List, Optional

from pydantic import BaseModel, Field

from app.schemas.dataset_portal import BaseResponse


class WandbConfigItem(BaseModel):
    """A single saved WandB configuration"""
    name: str
    wandb_api_key: Optional[str] = None
    wandb_entity: Optional[str] = None
    wandb_project: Optional[str] = None
    wandb_exp_name: Optional[str] = None
    wandb_save_dir: Optional[str] = None


class UserExperimentPropertyItem(BaseModel):
    """User experiment property response (list of wandb configs)"""
    wandb_configs: List[WandbConfigItem] = []


class AddWandbConfigRequest(BaseModel):
    """Add a new WandB configuration"""
    name: str = Field(..., max_length=64)
    wandb_api_key: Optional[str] = Field(default=None, max_length=256)
    wandb_entity: Optional[str] = Field(default=None, max_length=128)
    wandb_project: Optional[str] = Field(default=None, max_length=128)
    wandb_exp_name: Optional[str] = Field(default=None, max_length=256)
    wandb_save_dir: Optional[str] = Field(default=None, max_length=512)


class WandbApiKeyConfig(BaseModel):
    """WandB API Key configuration (unmasked, for runtime injection)"""
    wandb_api_key: Optional[str] = Field(
        default=None,
        description="Weights & Biases API Key",
    )
    wandb_entity: Optional[str] = Field(
        default=None,
        description="WandB team/entity name",
    )
    wandb_project: Optional[str] = Field(
        default=None,
        description="WandB project name",
    )
    wandb_exp_name: Optional[str] = Field(
        default=None,
        description="WandB experiment name template",
    )
    wandb_save_dir: Optional[str] = Field(
        default=None,
        description="WandB save directory template",
    )


class UserExperimentPropertyResponse(BaseResponse):
    data: UserExperimentPropertyItem


class WandbApiKeyResponse(BaseResponse):
    data: WandbApiKeyConfig
