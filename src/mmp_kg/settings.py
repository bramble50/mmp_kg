"""Runtime configuration for mmp_kg.

Settings come from the environment (or a ``.env`` file in the working
directory), so the package can be installed with ``pip install .`` and
configured afterwards.  This replaces the old ``config.py``, which had to be
edited in-place before installation.

Every setting may be overridden with an ``MMPKG_``-prefixed environment
variable, e.g. ``MMPKG_CHEMBL_SQLITE_DB=/data/chembl_37.db``.
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration for the ChEMBL -> mmpdb -> Neo4j pipeline."""

    model_config = SettingsConfigDict(
        env_prefix="MMPKG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Data sources -----------------------------------------------------
    chembl_sqlite_db: Path = Field(
        default=Path("chembl_37.db"),
        description="Path to a ChEMBL SQLite dump (see tools/fetch_chembl_dump.sh).",
    )

    # --- Working files ----------------------------------------------------
    temp_dir: Path = Field(
        default=Path("./mmpkg_work"),
        description="Directory for intermediate SMILES, properties and fragdb files.",
    )
    cpu_cores: int = Field(
        default_factory=lambda: os.cpu_count() or 4,
        description="Parallelism for mmpdb fragment.",
    )

    # --- Neo4j ------------------------------------------------------------
    neo4j_uri: str = Field(
        default="bolt://localhost:7687",
        description="Bolt URI of the target Neo4j instance.",
    )
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("neo4j")
    neo4j_database: str = Field(
        default="neo4j",
        description=(
            "Target database. Neo4j Community Edition supports exactly one "
            "standard database, so this is normally left as 'neo4j'."
        ),
    )
    batch_size: int = Field(
        default=10_000, description="Rows per UNWIND batch when writing to Neo4j."
    )

    # --- Graph content ----------------------------------------------------
    assay_types: tuple[str, ...] = Field(
        default=("A", "P"),
        description=(
            "ChEMBL assay_type codes to include. 'A' is ADME, 'P' is "
            "physicochemical (logD, solubility, pKa). The original code used "
            "'A' alone, which excluded logD and solubility."
        ),
    )

    property_scales: tuple[str, ...] = Field(
        default=("raw", "log", "z"),
        description=(
            "Scales written for each assay, and so indexed by mmpdb as "
            "separate properties. 'raw' is the ChEMBL value unchanged, 'log' "
            "puts concentration/rate quantities on a log10 scale and bounded "
            "percentages on a logit scale, and 'z' standardises that scale to "
            "unit standard deviation so that effect sizes are comparable "
            "between properties. See mmp_kg.utils.property_scaling."
        ),
    )

    property_transforms: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Override the transform chosen for a property, as "
            "{'<assay label>': 'log10'|'logit'|'identity'}. Only needed where "
            "the reported standard_type and standard_units do not describe the "
            "quantity."
        ),
    )

    require_exact_relation: bool = Field(
        default=False,
        description=(
            "Keep only measurements whose standard_relation is exactly '='. By "
            "default, rows with no relation are kept (in ChEMBL a null relation "
            "normally means an exact value) while censored results ('<', '>', "
            "...) and other inexact relations ('~', '!=') are excluded."
        ),
    )

    @field_validator("chembl_sqlite_db", "temp_dir", mode="after")
    @classmethod
    def _expand_user(cls, value: Path) -> Path:
        """Expand a leading '~' once, here, rather than at each use site.

        A quoted '~/work' reaches us verbatim, because the shell only expands
        an unquoted tilde. Left alone it is a literal directory name, so the
        directory would be created in the working directory while anything
        that does expand the path looks under the real home.
        """
        return value.expanduser()

    @field_validator("property_scales", mode="after")
    @classmethod
    def _known_scales(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Reject an unknown scale here rather than part-way through a build."""
        from mmp_kg.utils.property_scaling import SCALES

        unknown = sorted(set(value) - set(SCALES))
        if unknown:
            raise ValueError(
                f"Unknown property scale(s) {unknown}; available: {list(SCALES)}."
            )
        if not value:
            raise ValueError("At least one property scale is required.")
        return value

    def ensure_temp_dir(self) -> Path:
        """Create the working directory and return the path actually used."""
        resolved = self.temp_dir.expanduser().resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved


_settings: Settings | None = None


def get_settings(**overrides) -> Settings:
    """Return the process-wide settings, optionally overridden (used by tests)."""
    global _settings
    if overrides:
        return Settings(**overrides)
    if _settings is None:
        _settings = Settings()
    return _settings


def set_settings(settings: Settings) -> None:
    """Replace the process-wide settings (used by the CLI and by tests)."""
    global _settings
    _settings = settings
