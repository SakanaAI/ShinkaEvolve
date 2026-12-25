from typing import TYPE_CHECKING

from shinka._lazy import make_lazy_exports

from .general import (
    parse_time_to_seconds,
    load_results,
    load_configs_from_yaml,
    truncate_log_tail,
)
from .languages import get_language_extension

if TYPE_CHECKING:
    from .load_df import (
        load_programs_to_df,
        get_path_to_best_node,
        store_best_path,
        load_prompts_to_df,
    )
    from .utils_hydra import (
        build_cfgs_from_python,
        add_evolve_markers,
        chdir_to_function_dir,
        wrap_object,
        load_hydra_config,
    )
else:
    __getattr__, __dir__ = make_lazy_exports(__name__, "load_df", "utils_hydra")

__all__ = [
    "load_programs_to_df",
    "get_path_to_best_node",
    "store_best_path",
    "parse_time_to_seconds",
    "load_results",
    "build_cfgs_from_python",
    "add_evolve_markers",
    "chdir_to_function_dir",
    "wrap_object",
    "load_hydra_config",
    "load_configs_from_yaml",
    "truncate_log_tail",
    "get_language_extension",
    "load_prompts_to_df",
]
