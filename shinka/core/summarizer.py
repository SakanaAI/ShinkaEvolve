from dataclasses import replace
from typing import Any, List, Optional, Tuple
import logging
import json
import os
import random
import re
import tempfile
from pathlib import Path
from shinka.database import Program
from shinka.llm import LLMClient
from shinka.prompts import (
    construct_individual_program_msg,
    META_STEP1_SYSTEM_MSG,
    META_STEP1_USER_MSG,
    META_STEP2_SYSTEM_MSG,
    META_STEP2_USER_MSG,
    META_STEP3_SYSTEM_MSG,
    META_STEP3_USER_MSG,
)

logger = logging.getLogger(__name__)

_REC_ITEM_RE = re.compile(r"^\s*(?:\d+[.)]\s+|[-*•]\s+)")
_REC_PREFIX_RE = re.compile(r"^\s*(?:\d+[.)]\s+|[-*•]\s+)")


def _render_prompt_template(template: str, replacements: dict[str, str]) -> str:
    """Substitute prompt placeholders in a single pass so inserted code or text
    cannot trigger secondary replacements on later placeholders."""
    if not replacements:
        return template
    pattern = re.compile(
        "|".join(re.escape(key) for key in sorted(replacements, key=len, reverse=True))
    )
    return pattern.sub(lambda match: replacements[match.group(0)], template)


def _program_patch_name(program: Program) -> str:
    """Return the program's patch_name safely even when metadata is None or sparse."""
    metadata = program.metadata
    if isinstance(metadata, dict):
        patch_name = metadata.get("patch_name")
        if patch_name is not None:
            return str(patch_name)
    return "unknown"

# File in the run directory that carries the meta state across sessions.
META_STATE_FILENAME = "meta_memory.json"

# (state attribute, heading, introduction) of each meta output file section.
_META_OUTPUT_SECTIONS = (
    (
        "meta_summary",
        "# INDIVIDUAL PROGRAM SUMMARIES",
        "The following are summaries of individual programs "
        "evaluated since the last meta update:",
    ),
    (
        "meta_scratch_pad",
        "# GLOBAL INSIGHTS SCRATCHPAD",
        "The following are global insights about optimization "
        "approaches and their effectiveness:",
    ),
    (
        "meta_recommendations",
        "# META RECOMMENDATIONS",
        "The following are actionable recommendations for the next "
        "program generations:",
    ),
)


def _as_count(value: Any) -> int:
    """A stored program count as an int; 0 when it is missing or unusable."""
    try:
        return max(int(value), 0)
    except (TypeError, ValueError):
        return 0


class MetaSummarizer:
    """Handles meta-level summarization and recommendation generation."""

    def __init__(
        self,
        meta_llm_client: Optional[LLMClient] = None,
        language: str = "python",
        use_text_feedback: bool = False,
        max_recommendations: int = 5,
        async_mode: bool = False,
    ):
        self.meta_llm_client = meta_llm_client
        self.language = language
        self.use_text_feedback = use_text_feedback
        self.max_recommendations = max_recommendations
        self.async_mode = async_mode  # Flag for async mode

        # Meta state
        self.meta_summary = None
        self.meta_scratch_pad = None  # New: Global insights scratchpad
        self.meta_recommendations = None
        self.meta_recommendations_history = []

        # Track programs evaluated since last meta query for persistent memory
        self._evaluated_since_last_meta: List[Program] = []
        self._tracked_program_ids: set[str] = set()

        # Track the accumulated count of programs processed in meta updates
        self.total_programs_processed = 0

        # Where the state is saved after every change (None: not persisted)
        self._state_path: Optional[Path] = None

    @property
    def evaluated_since_last_meta(self) -> List[Program]:
        """Programs evaluated since the last meta update."""
        return self._evaluated_since_last_meta

    @evaluated_since_last_meta.setter
    def evaluated_since_last_meta(self, programs: List[Program]) -> None:
        self._evaluated_since_last_meta = programs
        self._tracked_program_ids = {prog.id for prog in programs}

    def persist_state_in(self, results_dir: str) -> None:
        """Keep the meta state on disk in the run directory from now on."""
        self._state_path = Path(results_dir) / META_STATE_FILENAME

    def persist_state(self) -> None:
        """Save the meta state if a run directory was set for it."""
        if self._state_path is not None:
            self.save_meta_state(str(self._state_path))

    def restore_persisted_state(self) -> bool:
        """Reload the meta state an earlier session left in the run directory."""
        if self._state_path is None:
            return False
        loaded = self.load_meta_state(str(self._state_path))
        meta_dir = self._state_path.parent / "meta"
        try:
            restored = self._restore_from_meta_output(meta_dir)
        except Exception as e:
            # Meta state is an aid; a damaged file must not stop the resume.
            logger.warning(f"Failed to restore meta state from {meta_dir}: {e}")
            restored = False
        return loaded or restored

    def _restore_from_meta_output(self, meta_dir: Path) -> bool:
        """Recover the state from the newest ``meta_<N>.txt`` of earlier sessions.

        Sessions that ended before the state file was written left only these
        output files. They hold the summaries, scratchpad and recommendations
        and the number of processed programs; the programs that were still
        waiting for a summary cannot be recovered from them.

        The state file is written before each output file. An output that
        counts more processed programs than the loaded state therefore means
        the state file is a leftover of an older session, and the output wins.
        """
        outputs = {}
        for path in meta_dir.glob("meta_*.txt"):
            processed = path.stem.removeprefix("meta_")
            if processed.isdecimal():
                outputs[int(processed)] = path
        if not outputs or max(outputs) <= self.total_programs_processed:
            return False

        total_processed = max(outputs)
        try:
            # The file is not written atomically: a killed session can leave it
            # cut inside a character.
            text = outputs[total_processed].read_text(
                encoding="utf-8", errors="replace"
            )
        except OSError as e:
            logger.warning(f"Failed to read {outputs[total_processed]}: {e}")
            return False

        # The output replaces a stale state as a whole: the programs it still
        # lists were summarized long ago, and so were the sections it holds.
        self.evaluated_since_last_meta = []
        sections = []
        for attribute, heading, introduction in _META_OUTPUT_SECTIONS:
            setattr(self, attribute, None)
            prefix = f"{heading}\n\n{introduction}\n\n"
            start = text.find(prefix)
            if start != -1:
                sections.append((start, start + len(prefix), attribute))
        sections.sort()
        ends = [start for start, _, _ in sections[1:]] + [len(text)]
        for (_, content_start, attribute), end in zip(sections, ends):
            setattr(self, attribute, text[content_start:end].strip() or None)

        self.meta_recommendations_history = (
            [self.meta_recommendations] if self.meta_recommendations else []
        )
        # Later outputs must not reuse the file names of the earlier sessions.
        self.total_programs_processed = total_processed
        logger.info(
            f"Restored meta state from {outputs[total_processed]} "
            f"({total_processed} programs processed)"
        )
        return True

    def add_evaluated_program(self, program: Program) -> None:
        """Add newly evaluated program to the tracking list."""
        logger.debug(
            f"Evaluating program {program.id} for meta memory: "
            f"correct={program.correct}"
        )
        if len(self._tracked_program_ids) != len(self._evaluated_since_last_meta):
            self._tracked_program_ids = {
                tracked.id for tracked in self._evaluated_since_last_meta
            }
        if program.id in self._tracked_program_ids:
            # A resumed run can replay a program the restored state already holds.
            return

        # Track ALL evaluated programs (both correct and incorrect)
        # for meta learning
        self._evaluated_since_last_meta.append(program)
        self._tracked_program_ids.add(program.id)
        logger.info(
            f"Added program {program.id} to meta memory tracking "
            f"(correct={program.correct}, "
            f"total: {len(self.evaluated_since_last_meta)})"
        )

        # Log when we're getting close to the meta update threshold
        if hasattr(self, "_last_logged_count"):
            if len(self.evaluated_since_last_meta) != self._last_logged_count:
                logger.debug(
                    f"Meta memory: {len(self.evaluated_since_last_meta)} "
                    f"programs tracked"
                )
        self._last_logged_count = len(self.evaluated_since_last_meta)
        self.persist_state()

    def should_update_meta(self, meta_rec_interval: Optional[int]) -> bool:
        """Check if meta update should be performed based on interval.

        Now triggers based on the number of unprocessed programs rather than
        generation intervals for better timing with parallel jobs.
        """
        if meta_rec_interval is None:
            return False

        # In async mode, the async wrapper handles LLM client, so don't check it
        # In sync mode, we need a meta_llm_client
        if not self.async_mode and not self.meta_llm_client:
            return False

        # Use number of unprocessed programs instead of generation count
        unprocessed_count = len(self.evaluated_since_last_meta)
        return unprocessed_count >= meta_rec_interval

    def update_meta_memory(
        self, best_program: Optional[Program] = None
    ) -> Tuple[Optional[str], float]:
        """
        Perform 3-step meta-analysis and update internal state.
        Returns tuple of (updated_recommendations, total_cost) or
        (None, 0.0) if no update occurred.
        """
        if not self.meta_llm_client:
            logger.warning("No meta LLM client configured")
            return None, 0.0

        # Use recently evaluated programs for memory scratchpad
        # Make a copy to avoid issues if the list is modified during processing
        programs_to_analyze = (
            self.evaluated_since_last_meta.copy()
            if self.evaluated_since_last_meta
            else []
        )

        if len(programs_to_analyze) == 0:
            logger.info("No programs evaluated since last meta query, skipping")
            return None, 0.0

        total_meta_cost = 0.0
        summarized_indices: set[int] = set()

        try:
            # Step 1: Create individual program summaries
            (
                individual_summaries,
                step1_cost,
                summarized_indices,
            ) = self._step1_individual_summaries_with_indices(programs_to_analyze)
            total_meta_cost += step1_cost
            if not individual_summaries:
                logger.error("Step 1 failed - no individual summaries generated")
                return None, total_meta_cost

            # Step 2: Generate global insights scratchpad
            global_insights, step2_cost = self._step2_global_insights(
                individual_summaries, best_program
            )
            total_meta_cost += step2_cost
            if not global_insights:
                logger.error("Step 2 failed - no global insights generated")
                return None, total_meta_cost

            # Step 3: Generate recommendations based on insights
            recommendations, step3_cost = self._step3_generate_recommendations(
                global_insights, best_program
            )
            total_meta_cost += step3_cost
            if not recommendations:
                logger.error("Step 3 failed - no recommendations generated")
                return None, total_meta_cost

            # Update internal state
            # Concatenate new individual summaries to existing ones
            if self.meta_summary:
                self.meta_summary += "\n\n" + individual_summaries
            else:
                self.meta_summary = individual_summaries

            self.meta_scratch_pad = global_insights
            self.meta_recommendations = recommendations

            # Store the newly generated recommendations in history immediately
            if recommendations and isinstance(recommendations, str):
                self.meta_recommendations_history.append(recommendations)
                logger.debug(
                    f"Added new recommendations to history "
                    f"(total: {len(self.meta_recommendations_history)})"
                )

            logger.info(
                f"==> Meta-analysis completed successfully with 3-step process (total cost: ${total_meta_cost:.4f})"
            )
        except Exception as e:
            logger.error(f"Failed to complete 3-step meta-analysis: {e}")
            return None, total_meta_cost

        # Remove only the programs that were actually summarized in Step 1,
        # keeping failed/skipped programs and any programs appended while LLM
        # calls were running.
        summarized_ids = {programs_to_analyze[idx].id for idx in summarized_indices}
        remaining = [
            program
            for program in self._evaluated_since_last_meta
            if program.id not in summarized_ids
        ]
        num_processed = len(self._evaluated_since_last_meta) - len(remaining)
        self.total_programs_processed += num_processed
        self.evaluated_since_last_meta = remaining
        logger.info(
            f"Processed and cleared {num_processed} programs from meta memory "
            f"(total processed: {self.total_programs_processed})"
        )
        self.persist_state()

        return (
            (
                self.meta_recommendations
                if isinstance(self.meta_recommendations, str)
                else None
            ),
            total_meta_cost,
        )

    def get_unprocessed_program_count(self) -> int:
        """Get the count of unprocessed programs awaiting meta analysis."""
        return len(self.evaluated_since_last_meta)

    def get_recommendations_history_count(self) -> int:
        """Get the count of previous recommendations stored in history."""
        return len(self.meta_recommendations_history)

    def get_total_programs_processed(self) -> int:
        """Get the total count of programs processed in meta updates."""
        return self.total_programs_processed

    def perform_final_summary(
        self, results_dir: str, best_program: Optional[Program] = None
    ) -> bool:
        """Perform a final meta summary if there are unprocessed programs."""
        if not self.meta_llm_client:
            logger.info("No meta LLM client configured, skipping final summary")
            return False

        unprocessed_count = len(self.evaluated_since_last_meta)
        if unprocessed_count == 0:
            logger.info("No unprocessed programs for final summary")
            return False

        logger.info(
            f"Performing final meta summary for {unprocessed_count} "
            f"remaining programs..."
        )

        updated_recs, meta_cost = self.update_meta_memory(best_program)
        if updated_recs:
            self.write_meta_output(results_dir)
            logger.info(f"Final meta summary completed (cost: ${meta_cost:.4f})")
            return True
        else:
            logger.warning("Final meta summary failed to generate recommendations")
            return False

    def _step1_individual_summaries(
        self, programs_to_analyze: List[Program]
    ) -> Tuple[Optional[str], float]:
        """Step 1: Create individual summaries for each program using batch queries."""
        summary, cost, _ = self._step1_individual_summaries_with_indices(
            programs_to_analyze
        )
        return summary, cost

    def _step1_individual_summaries_with_indices(
        self, programs_to_analyze: List[Program]
    ) -> Tuple[Optional[str], float, set[int]]:
        """Step 1 helper returning combined summaries, total cost, and summarized indices."""
        if not programs_to_analyze:
            logger.warning("No programs to analyze in Step 1")
            return None, 0.0, set()

        # Create individual program messages for batch processing
        user_messages, generation_ids, patch_names, correct_programs = [], [], [], []
        for program in programs_to_analyze:
            individual_program_msg = construct_individual_program_msg(
                program,
                language=self.language,
                include_text_feedback=self.use_text_feedback,
            )
            generation_ids.append(program.generation)
            patch_names.append(_program_patch_name(program))
            correct_programs.append(program.correct)
            user_msg = _render_prompt_template(
                META_STEP1_USER_MSG,
                {"{individual_program_msg}": individual_program_msg},
            )
            user_messages.append(user_msg)

        # Use batch query to process all programs
        num_programs = len(programs_to_analyze)
        logger.info(f"==> Step 1 - Processing {num_programs} programs with batch query")
        responses = self.meta_llm_client.batch_kwargs_query_indexed(
            num_samples=num_programs,
            msg=user_messages,
            system_msg=META_STEP1_SYSTEM_MSG,
        )

        if not responses:
            logger.error("Step 1: Failed to get responses from meta LLM client")
            return None, 0.0, set()

        # Combine all individual summaries
        total_cost = 0.0
        summaries_with_gen = []
        summarized_indices: set[int] = set()
        for original_index, response in responses:
            if response is not None:
                total_cost += response.cost or 0.0
            program_summary = (
                response.content.strip() if response and response.content else ""
            )
            if program_summary:
                summarized_indices.add(original_index)
                program_summary += "\n**Program Identifier:** "
                program_summary += (
                    f"Generation {generation_ids[original_index]} - "
                    f"Patch Name {patch_names[original_index]} - "
                    f"Correct Program: {correct_programs[original_index]}"
                )
                summaries_with_gen.append(
                    (generation_ids[original_index], program_summary)
                )
            else:
                logger.warning(f"Step 1: Empty response for program {original_index}")

        summaries_with_gen.sort(key=lambda x: x[0])
        combined_summaries = [summary for _, summary in summaries_with_gen]

        if not combined_summaries:
            logger.error("Step 1: No valid summaries generated")
            return None, total_cost, summarized_indices

        # Join all summaries with double newlines
        final_summary = "\n\n".join(combined_summaries)
        logger.info(
            f"==> Step 1 - {len(combined_summaries)}/{num_programs} "
            f"individual summaries generated (cost: ${total_cost:.4f})"
        )
        return final_summary, total_cost, summarized_indices

    def _step2_global_insights(
        self, individual_summaries: str, best_program: Optional[Program] = None
    ) -> Tuple[Optional[str], float]:
        """Step 2: Generate global insights from individual summaries."""
        previous_insights = self.meta_scratch_pad or "*No previous insights available.*"

        # Format best program information
        if best_program:
            best_program_info = construct_individual_program_msg(
                best_program,
                language=self.language,
                include_text_feedback=self.use_text_feedback,
            )
        else:
            best_program_info = "*No best program information available.*"

        user_msg = _render_prompt_template(
            META_STEP2_USER_MSG,
            {
                "{individual_summaries}": individual_summaries,
                "{previous_insights}": previous_insights,
                "{best_program_info}": best_program_info,
            },
        )
        llm_params = self.meta_llm_client.get_kwargs()
        response = self.meta_llm_client.query(
            msg=user_msg,
            system_msg=META_STEP2_SYSTEM_MSG,
            llm_kwargs=llm_params,
        )

        if response is None or not response.content:
            logger.error("Step 2: Failed to get response from meta LLM client")
            return None, (response.cost or 0.0) if response else 0.0

        cost = response.cost or 0.0
        logger.info(f"==> Step 2 - Global insights generated (cost: ${cost:.4f})")
        return response.content.strip(), cost

    def _step3_generate_recommendations(
        self, global_insights: str, best_program: Optional[Program] = None
    ) -> Tuple[Optional[str], float]:
        """Step 3: Generate recommendations based on global insights."""
        previous_recommendations = (
            self.meta_recommendations or "*No previous recommendations available.*"
        )

        # Format best program information
        if best_program:
            best_program_info = construct_individual_program_msg(
                best_program,
                language=self.language,
                include_text_feedback=self.use_text_feedback,
            )
        else:
            best_program_info = "*No best program information available.*"

        user_msg = _render_prompt_template(
            META_STEP3_USER_MSG,
            {
                "{global_insights}": global_insights,
                "{previous_recommendations}": previous_recommendations,
                "{max_recommendations}": str(self.max_recommendations),
                "{best_program_info}": best_program_info,
            },
        )

        llm_params = self.meta_llm_client.get_kwargs()
        response = self.meta_llm_client.query(
            msg=user_msg,
            system_msg=META_STEP3_SYSTEM_MSG,
            llm_kwargs=llm_params,
        )

        if response is None or not response.content:
            logger.error("Step 3: Failed to get response from meta LLM client")
            return None, (response.cost or 0.0) if response else 0.0

        cost = response.cost or 0.0
        logger.info(f"==> Step 3 - Recommendations generated (cost: ${cost:.4f})")
        return response.content.strip(), cost

    def get_current(
        self,
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Get current meta recommendations without updating."""
        recommendations = (
            self.meta_recommendations
            if isinstance(self.meta_recommendations, str)
            else None
        )
        summary = self.meta_summary if isinstance(self.meta_summary, str) else None
        scratch_pad = (
            self.meta_scratch_pad if isinstance(self.meta_scratch_pad, str) else None
        )

        # Debug logging
        logger.debug(
            f"get_current() returning: "
            f"recommendations={'Yes' if recommendations else 'No'}, "
            f"summary={'Yes' if summary else 'No'}, "
            f"scratch_pad={'Yes' if scratch_pad else 'No'}"
        )
        if recommendations:
            rec_preview = (
                recommendations[:100] + "..."
                if len(recommendations) > 100
                else recommendations
            )
            logger.debug(f"Current recommendations preview: {rec_preview}")

        return (recommendations, summary, scratch_pad)

    def get_sampled_recommendation(self) -> Optional[str]:
        """Sample a single recommendation from the current recommendations.

        Parses the numbered list of recommendations and returns one randomly.
        This can be used to provide diversity across parallel generations.

        Returns:
            A single recommendation string, or None if no recommendations exist.
        """
        logger.info(
            f"get_sampled_recommendation called, "
            f"meta_recommendations exists: {bool(self.meta_recommendations)}"
        )
        if not self.meta_recommendations or self.meta_recommendations == "none":
            logger.info("No meta recommendations available to sample from")
            return None

        # Parse numbered or bulleted recommendations (e.g. "1. ", "1) ", "• ", "- ")
        lines = self.meta_recommendations.strip().split("\n")

        # Group lines into recommendations (handle multi-line recommendations)
        recommendations = []
        current_rec = []
        for line in lines:
            if _REC_ITEM_RE.match(line):
                if current_rec:
                    recommendations.append("\n".join(current_rec))
                current_rec = [line]
            elif current_rec:
                current_rec.append(line)
        if current_rec:
            recommendations.append("\n".join(current_rec))

        if not recommendations:
            logger.debug("No parseable recommendations found")
            return None

        # Sample one randomly and remove the leading list marker (e.g., "1. " or "• ")
        sampled = random.choice(recommendations)
        sampled = _REC_PREFIX_RE.sub("", sampled, count=1)
        logger.info(
            f"Sampled 1 recommendation from {len(recommendations)} total: "
            f"{sampled[:80]}..."
        )
        return sampled

    def _build_previous_context(self) -> str:
        """Build context string from previous meta state."""
        context_parts = []

        if self.meta_summary and self.meta_summary != "none":
            context_parts.append("## Previous Summary")
            context_parts.append(str(self.meta_summary))

        if self.meta_recommendations and self.meta_recommendations != "none":
            rec_count = self._count_recommendations(self.meta_recommendations)
            context_parts.append(
                f"\n## Previous Recommendations "
                f"({rec_count}/{self.max_recommendations} items)"
            )
            context_parts.append(str(self.meta_recommendations))

        if not context_parts:
            return "*No previous memory state - this is the first meta update.*"

        return "\n".join(context_parts)

    def _count_recommendations(self, text: str) -> int:
        """Count recommendation items (numbered or bulleted lines)."""
        if not text:
            return 0
        return sum(1 for line in text.split("\n") if _REC_ITEM_RE.match(line))

    def save_meta_state(self, filepath: str) -> None:
        """Save the meta state to a file.

        Only saves:
        1. Current meta state (summary, scratchpad, recommendations)
        2. Unprocessed programs that haven't been summarized yet
        """
        try:
            # Only serialize unprocessed programs (those added since last meta update)
            unprocessed_programs_data = []
            failed_serializations = 0

            for i, prog in enumerate(self.evaluated_since_last_meta):
                try:
                    # Summaries never read the embeddings, which would make up
                    # nearly all of a file that is rewritten on every change,
                    # and most of the time it takes to serialize a program.
                    without_embeddings = replace(
                        prog, embedding=[], embedding_pca_2d=[], embedding_pca_3d=[]
                    )
                    unprocessed_programs_data.append(without_embeddings.to_dict())
                except Exception as e:
                    prog_id = prog.id if hasattr(prog, "id") else "unknown"
                    logger.warning(f"Failed to serialize program {i} ({prog_id}): {e}")
                    failed_serializations += 1

            meta_data = {
                "unprocessed_programs": unprocessed_programs_data,
                "meta_summary": self.meta_summary,
                "meta_scratch_pad": self.meta_scratch_pad,
                "meta_recommendations": self.meta_recommendations,
                "meta_recommendations_history": (self.meta_recommendations_history),
                "total_programs_meta_processed": self.total_programs_processed,
            }

            # Ensure directory exists
            filepath_obj = Path(filepath)
            filepath_obj.parent.mkdir(parents=True, exist_ok=True)
            # Write to a unique temporary file in the same directory, then
            # atomically replace so concurrent saves do not collide on one .tmp.
            fd, temp_name = tempfile.mkstemp(
                dir=str(filepath_obj.parent),
                prefix=f".{filepath_obj.name}.",
                suffix=".tmp",
            )
            temp_filepath = Path(temp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(meta_data, f, indent=2, default=str)
                temp_filepath.replace(filepath_obj)
            except Exception:
                if temp_filepath.exists():
                    try:
                        temp_filepath.unlink()
                    except OSError:
                        pass
                raise

            saved_count = len(unprocessed_programs_data)

            logger.debug(
                f"Saved meta state to {filepath}: "
                f"{saved_count} unprocessed programs, "
                f"summary: {'Yes' if self.meta_summary else 'No'}, "
                f"scratchpad: {'Yes' if self.meta_scratch_pad else 'No'}, "
                f"recommendations: {'Yes' if self.meta_recommendations else 'No'}, "
                f"history: {len(self.meta_recommendations_history)} items"
            )

            # Debug logging for what's being saved
            if self.meta_recommendations:
                rec_preview = (
                    self.meta_recommendations[:100] + "..."
                    if len(self.meta_recommendations) > 100
                    else self.meta_recommendations
                )
                logger.debug(f"Saving meta recommendations preview: {rec_preview}")
                logger.debug(
                    f"Saving meta recommendations length: "
                    f"{len(self.meta_recommendations)}"
                )
            else:
                logger.debug("No meta recommendations to save")

            # Debug: Log program IDs being saved
            if saved_count > 0:
                program_ids = [
                    prog.get("id", "no-id")[:8]
                    for prog in unprocessed_programs_data[:3]
                ]
                logger.debug(f"Sample unprocessed program IDs: {program_ids}...")

            if failed_serializations > 0:
                logger.warning(
                    f"Failed to serialize {failed_serializations} programs during save"
                )
        except Exception as e:
            logger.error(f"Failed to save meta state to {filepath}: {e}")
            import traceback

            logger.debug(f"Full traceback: {traceback.format_exc()}")
            # Clean up temp file if it exists
            temp_filepath = Path(filepath).with_suffix(".tmp")
            if temp_filepath.exists():
                try:
                    temp_filepath.unlink()
                except Exception:
                    pass

    def load_meta_state(self, filepath: str) -> bool:
        """Load the meta state from a file."""
        filepath_obj = Path(filepath)
        if not filepath_obj.exists():
            logger.info(f"No meta state file found at {filepath}")
            return False

        try:
            # Check file size and readability
            file_size = filepath_obj.stat().st_size
            if file_size == 0:
                logger.warning(f"Meta state file is empty: {filepath}")
                return False

            logger.info(f"Loading meta state from {filepath} (size: {file_size} bytes)")

            with open(filepath, "r", encoding="utf-8") as f:
                meta_data = json.load(f)

            # Validate the loaded data structure
            if not isinstance(meta_data, dict):
                logger.error(
                    f"Invalid meta state format: expected dict, got {type(meta_data)}"
                )
                return False

            # Support both old format (evaluated_programs) and new format
            # (unprocessed_programs)
            # for backward compatibility
            prog_list = meta_data.get("unprocessed_programs", [])
            if not prog_list and "evaluated_programs" in meta_data:
                # Backward compatibility: load from old format but warn
                prog_list = meta_data.get("evaluated_programs", [])
                logger.warning(
                    "Loading from old meta memory format with all evaluated programs"
                )

            prog_count = len(prog_list)
            logger.info(f"Meta state contains {prog_count} unprocessed programs")

            # Debug: Log the first program structure if available
            if prog_count > 0:
                logger.debug(
                    f"First program keys: "
                    f"{list(prog_list[0].keys()) if prog_list[0] else 'None'}"
                )

            # Restore evaluated programs with error handling
            restored_programs = []
            failed_programs = 0

            for i, prog_dict in enumerate(prog_list):
                try:
                    if not prog_dict:
                        logger.warning(f"Program {i} is None or empty")
                        failed_programs += 1
                        continue

                    if not isinstance(prog_dict, dict):
                        logger.warning(f"Program {i} is not a dict: {type(prog_dict)}")
                        failed_programs += 1
                        continue

                    # Check if required fields exist
                    required_fields = ["id", "code", "language", "generation"]
                    missing_fields = [f for f in required_fields if f not in prog_dict]
                    if missing_fields:
                        logger.warning(
                            f"Program {i} missing required fields: {missing_fields}"
                        )
                        failed_programs += 1
                        continue

                    program = Program.from_dict(prog_dict)
                    restored_programs.append(program)
                    logger.debug(f"Successfully restored program {i}: {program.id}")

                except Exception as e:
                    logger.warning(f"Failed to restore program {i}: {e}")
                    logger.debug(f"Program {i} data: {prog_dict}")
                    failed_programs += 1

            self.evaluated_since_last_meta = restored_programs

            if failed_programs > 0:
                logger.warning(
                    f"Failed to restore {failed_programs}/{prog_count} programs"
                )

            logger.info(
                f"Successfully restored {len(restored_programs)} "
                f"unprocessed programs to memory"
            )

            # Restore meta state
            self.meta_summary = meta_data.get("meta_summary")
            self.meta_scratch_pad = meta_data.get("meta_scratch_pad")
            self.meta_recommendations = meta_data.get("meta_recommendations")
            self.meta_recommendations_history = meta_data.get(
                "meta_recommendations_history", []
            )
            self.total_programs_processed = _as_count(
                meta_data.get("total_programs_meta_processed")
            )

            # Debug logging for meta recommendations
            if self.meta_recommendations:
                rec_preview = (
                    self.meta_recommendations[:100] + "..."
                    if len(self.meta_recommendations) > 100
                    else self.meta_recommendations
                )
                logger.debug(f"Loaded meta recommendations preview: {rec_preview}")
                logger.debug(
                    f"Meta recommendations length: {len(self.meta_recommendations)}"
                )
            else:
                logger.debug("No meta recommendations found in loaded data")

            logger.info(
                f"Successfully restored meta state: "
                f"{len(self.evaluated_since_last_meta)} unprocessed programs, "
                f"summary: {'Yes' if self.meta_summary else 'No'}, "
                f"scratchpad: {'Yes' if self.meta_scratch_pad else 'No'}, "
                f"recommendations: {'Yes' if self.meta_recommendations else 'No'}, "
                f"history: {len(self.meta_recommendations_history)} items"
            )
            return True

        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in meta state file {filepath}: {e}")
            return False
        except Exception as e:
            logger.error(f"Failed to load meta state from {filepath}: {e}")
            import traceback

            logger.debug(f"Full traceback: {traceback.format_exc()}")
            return False

    def format_meta_output(self) -> str:
        """Render the summaries, scratchpad and recommendations as one text."""
        sections = [
            f"{heading}\n\n{introduction}\n\n{getattr(self, attribute)}"
            for attribute, heading, introduction in _META_OUTPUT_SECTIONS
            if getattr(self, attribute)
        ]
        return "\n\n".join(sections)

    def write_meta_output(self, results_dir: str) -> None:
        """Write meta summary, scratchpad, and recommendations to a file."""
        output_str = self.format_meta_output()

        if output_str:
            # Create meta subdirectory if it doesn't exist
            meta_dir = Path(results_dir) / "meta"
            meta_dir.mkdir(parents=True, exist_ok=True)

            meta_path = meta_dir / f"meta_{self.total_programs_processed}.txt"
            with meta_path.open("w", encoding="utf-8") as f:
                f.write(output_str)
            logger.info(f"Wrote meta output to {meta_path}")
