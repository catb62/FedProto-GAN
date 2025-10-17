"""Custom FedProto strategy for Federated Prototype Learning.

This class is adapted from Flower's strategy implementations and brings the
full method set (including `start`) locally for end-to-end editing.
"""

from collections.abc import Iterable
from logging import INFO, WARNING
from pathlib import Path
from typing import Callable, Optional

import pickle

import numpy as np
import torch
from torchvision.utils import save_image

from flwr.common import (
    ArrayRecord,
    ConfigRecord,
    Message,
    MessageType,
    MetricRecord,
    RecordDict,
    log,
)
from flwr.server import Grid

# Import base Result/Strategy utilities from Flower
from flwr.serverapp.strategy.result import Result
from flwr.serverapp.strategy.strategy import Strategy
from flwr.serverapp.strategy.strategy_utils import (
    aggregate_arrayrecords,
    aggregate_metricrecords,
    sample_nodes,
    validate_message_reply_consistency,
    log_strategy_start_info,
)


# pylint: disable=too-many-instance-attributes
class FedProto(Strategy):
    """Federated Prototype Learning strategy (custom).

    Parameters follow the same interface as Flower strategies for easy
    integration in this repository.
    """

    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def __init__(
        self,
        fraction_train: float = 1.0,
        fraction_evaluate: float = 1.0,
        min_train_nodes: int = 2,
        min_evaluate_nodes: int = 2,
        min_available_nodes: int = 2,
        weighted_by_key: str = "num-examples",
        arrayrecord_key: str = "arrays",
        configrecord_key: str = "config",
        train_metrics_aggr_fn: Optional[
            Callable[[list[RecordDict], str], MetricRecord]
        ] = None,
        evaluate_metrics_aggr_fn: Optional[
            Callable[[list[RecordDict], str], MetricRecord]
        ] = None,
    ) -> None:
        self.fraction_train = fraction_train
        self.fraction_evaluate = fraction_evaluate
        self.min_train_nodes = min_train_nodes
        self.min_evaluate_nodes = min_evaluate_nodes
        self.min_available_nodes = min_available_nodes
        self.weighted_by_key = weighted_by_key
        self.arrayrecord_key = arrayrecord_key
        self.configrecord_key = configrecord_key
        self.train_metrics_aggr_fn = train_metrics_aggr_fn or aggregate_metricrecords
        self.evaluate_metrics_aggr_fn = (
            evaluate_metrics_aggr_fn or aggregate_metricrecords
        )

        self.feature_save_dir = Path("global_feature_images")
        if self.fraction_evaluate == 0.0:
            self.min_evaluate_nodes = 0
            log(
                WARNING,
                "fraction_evaluate is set to 0.0. Federated evaluation will be skipped.",
            )
        if self.fraction_train == 0.0:
            self.min_train_nodes = 0
            log(
                WARNING,
                "fraction_train is set to 0.0. Federated training will be skipped.",
            )

        self.global_feature_images: Optional[list[Optional[np.ndarray]]] = None
        self.global_feature_counts: Optional[np.ndarray] = None

    def summary(self) -> None:
        """Log summary configuration of the strategy."""
        log(INFO, "\t├──> Sampling:")
        log(
            INFO,
            "\t│\t├──Fraction: train (%.2f) | evaluate ( %.2f)",
            self.fraction_train,
            self.fraction_evaluate,
        )
        log(
            INFO,
            "\t│\t├──Minimum nodes: train (%d) | evaluate (%d)",
            self.min_train_nodes,
            self.min_evaluate_nodes,
        )
        log(INFO, "\t│\t└──Minimum available nodes: %d", self.min_available_nodes)
        log(INFO, "\t└──> Keys in records:")
        log(INFO, "\t\t├── Weighted by: '%s'", self.weighted_by_key)
        log(INFO, "\t\t├── ArrayRecord key: '%s'", self.arrayrecord_key)
        log(INFO, "\t\t└── ConfigRecord key: '%s'", self.configrecord_key)

    def _update_global_feature_images(
        self,
        feature_images_list: list[np.ndarray],
        counts_list: list[np.ndarray],
        valid_masks_list: list[np.ndarray],
    ) -> None:
        """Maintain per-class feature images with highest sample counts."""
        if not feature_images_list:
            return

        log(
            INFO,
            "aggregate_train: received feature images from %d clients",
            len(feature_images_list),
        )

        for feature_images, counts, valid_mask in zip(
            feature_images_list, counts_list, valid_masks_list
        ):
            feature_arr = np.asarray(feature_images)
            counts_arr = np.asarray(counts, dtype=np.float64)
            mask_arr = np.asarray(valid_mask, dtype=bool)
            num_classes = feature_arr.shape[0]

            if self.global_feature_images is None:
                self.global_feature_images = [np.copy(feature_arr[idx]) for idx in range(num_classes)]
                self.global_feature_counts = np.zeros(num_classes, dtype=np.float64)
                for idx in range(num_classes):
                    if bool(mask_arr[idx]):
                        self.global_feature_counts[idx] = max(0.0, float(counts_arr[idx]))
                log(INFO, "aggregate_train: initialized global features from first client batch")
                continue

            if self.global_feature_counts is None:
                self.global_feature_counts = np.zeros(
                    len(self.global_feature_images), dtype=np.float64
                )

            log(INFO, "aggregate_train: client counts %s", counts_arr.tolist())

            updates: list[tuple[int, float, str]] = []
            for cls_idx in range(num_classes):
                if not bool(mask_arr[cls_idx]):
                    continue
                candidate_count = max(0.0, float(counts_arr[cls_idx]))
                current_count = float(self.global_feature_counts[cls_idx])
                if candidate_count > current_count:
                    self.global_feature_images[cls_idx] = np.copy(feature_arr[cls_idx])
                    self.global_feature_counts[cls_idx] = candidate_count
                    updates.append((cls_idx, candidate_count, "higher"))
                elif candidate_count == current_count:
                    self.global_feature_images[cls_idx] = np.copy(feature_arr[cls_idx])
                    self.global_feature_counts[cls_idx] = candidate_count
                    updates.append((cls_idx, candidate_count, "tie"))

            if updates:
                for cls_idx, cls_count, reason in updates:
                    description = "higher count" if reason == "higher" else "same count (replaced)"
                    log(
                        INFO,
                        "aggregate_train: updated class %d with %s=%s",
                        cls_idx,
                        description,
                        cls_count,
                    )
            else:
                log(INFO, "aggregate_train: no feature image updates from this client")

    def _persist_global_feature_images(self, server_round: int) -> None:
        """Persist current global feature images and counts as PNGs."""
        if not self.global_feature_images:
            return
        if self.global_feature_counts is None:
            return

        round_dir = self.feature_save_dir / f"round_{server_round:03d}"
        try:
            round_dir.mkdir(parents=True, exist_ok=True)
        except Exception as err:  # noqa: BLE001
            log(INFO, "aggregate_train: failed to create directory %s (%s)", round_dir, err)
            return

        counts_path = round_dir / "counts.txt"
        try:
            with counts_path.open("w", encoding="utf-8") as count_file:
                for idx, count in enumerate(self.global_feature_counts):
                    count_file.write(f"class {idx}: {float(count):.0f}\n")
        except Exception as err:  # noqa: BLE001
            log(INFO, "aggregate_train: failed to write counts file (%s)", err)

        for cls_idx, img in enumerate(self.global_feature_images):
            if img is None:
                continue
            try:
                tensor = torch.from_numpy(np.asarray(img)).float()
                if tensor.ndim == 2:
                    tensor = tensor.unsqueeze(0)
                elif tensor.ndim == 3 and tensor.shape[0] not in (1, 3):
                    tensor = tensor.permute(2, 0, 1)
                min_val = tensor.min().item()
                max_val = tensor.max().item()
                if max_val == min_val:
                    max_val = min_val + 1e-6
                value_range = (min_val, max_val)
                save_image(
                    tensor,
                    round_dir / f"class_{cls_idx:02d}.png",
                    normalize=True,
                    value_range=value_range,
                )
            except Exception as err:  # noqa: BLE001
                log(
                    INFO,
                    "aggregate_train: failed to save feature image for class %d (%s)",
                    cls_idx,
                    err,
                )

    def _construct_messages(
        self, record: RecordDict, node_ids: list[int], message_type: str
    ) -> Iterable[Message]:
        """Construct N Messages carrying the same RecordDict payload."""
        messages = []
        for node_id in node_ids:
            message = Message(
                content=record,
                message_type=message_type,
                dst_node_id=node_id,
            )
            messages.append(message)
        return messages

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        """Configure the next round of federated training."""
        if self.fraction_train == 0.0:
            return []
        num_nodes = int(len(list(grid.get_node_ids())) * self.fraction_train)
        sample_size = max(num_nodes, self.min_train_nodes)
        node_ids, num_total = sample_nodes(grid, self.min_available_nodes, sample_size)
        log(
            INFO,
            "configure_train: Sampled %s nodes (out of %s)",
            len(node_ids),
            len(num_total),
        )
        config["server-round"] = server_round

        if self.global_feature_images is None:
            serialized_feature_images = pickle.dumps([])
        else:
            serialized_feature_images = pickle.dumps(self.global_feature_images)

        if self.global_feature_counts is None:
            serialized_feature_counts = pickle.dumps(np.zeros((0,), dtype=np.float64))
        else:
            serialized_feature_counts = pickle.dumps(self.global_feature_counts)

        config["global_feature_images"] = serialized_feature_images
        config["global_feature_counts"] = serialized_feature_counts

        record = RecordDict({self.arrayrecord_key: arrays, self.configrecord_key: config})
        return self._construct_messages(record, node_ids, MessageType.TRAIN)

    def _check_and_log_replies(
        self, replies: Iterable[Message], is_train: bool, validate: bool = True
    ) -> tuple[list[Message], list[Message]]:
        """Check replies for errors and log them."""
        if not replies:
            return [], []

        valid_replies: list[Message] = []
        error_replies: list[Message] = []
        for msg in replies:
            if msg.has_error():
                error_replies.append(msg)
            else:
                valid_replies.append(msg)

        log(
            INFO,
            "%s: Received %s results and %s failures",
            "aggregate_train" if is_train else "aggregate_evaluate",
            len(valid_replies),
            len(error_replies),
        )

        for msg in error_replies:
            log(
                INFO,
                "\t> Received error in reply from node %d: %s",
                msg.metadata.src_node_id,
                msg.error.reason,
            )

        if validate and valid_replies:
            validate_message_reply_consistency(
                replies=[msg.content for msg in valid_replies],
                weighted_by_key=self.weighted_by_key,
                check_arrayrecord=is_train,
            )

        return valid_replies, error_replies

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """Aggregate ArrayRecords (per-class prototype averaging) and MetricRecords.

        For prototype learning, clients upload prototype model weights where
        `embedding.weight` has shape (num_classes, prototype_dim). We aggregate
        per class using the per-class counts from metrics (keys like
        "class{idx}-examples"). If a given class has zero total count across
        all clients, we keep the value from the first valid reply.
        """
        valid_replies, _ = self._check_and_log_replies(replies, is_train=True)

        arrays, metrics = None, None
        if valid_replies:
            reply_contents = [msg.content for msg in valid_replies]

            # Build per-class weighted average for embedding.weight if present
            try:
                # Extract first reply's ArrayRecord using configured key
                first_arrays = reply_contents[0].array_records[self.arrayrecord_key]
                # Expect key 'embedding.weight'
                if "embedding.weight" in first_arrays:
                    # Collect embeddings and per-class counts from all replies
                    weights_list = []  # list of np.ndarray for embedding.weight (C, D)
                    counts_list = []   # list of np.ndarray for class counts (C,)
                    feature_images_list: list[np.ndarray] = []
                    feature_valid_masks_list: list[np.ndarray] = []
                    for record in reply_contents:
                        arr = record.array_records[self.arrayrecord_key]
                        emb = arr["embedding.weight"].numpy()  # (C, D)
                        weights_list.append(emb)

                        # Deserialize class counts strictly from config[num_per_classes] (array form)
                        cfg = record.config_records[self.configrecord_key]
                        num_classes_arr = pickle.loads(cfg["num_per_classes"])  # list[int] length C
                        C = emb.shape[0]
                        counts = np.zeros((C,), dtype=np.float64)
                        for cls in range(C):
                            counts[cls] = float(num_classes_arr[cls] if cls < len(num_classes_arr) else 0.0)
                        counts_list.append(counts)
                        feature_images_np = pickle.loads(cfg["feature_images"])
                        masks = pickle.loads(cfg["feature_images_mask"])
                        feature_valid_masks_list.append(np.asarray(masks, dtype=bool))
                        feature_images_list.append(feature_images_np)

                    self._update_global_feature_images(
                        feature_images_list,
                        counts_list,
                        feature_valid_masks_list,
                    )
                    self._persist_global_feature_images(server_round)

                    # Aggregate per class
                    C, D = weights_list[0].shape
                    agg = np.zeros((C, D), dtype=weights_list[0].dtype)
                    total_counts = np.zeros((C,), dtype=np.float64)
                    for emb, cnt in zip(weights_list, counts_list):
                        total_counts += cnt
                        # accumulate weighted sums class-wise
                        agg += (cnt[:, None] * emb)

                    # finalize: divide where total_counts > 0, else fallback to first reply
                    first_emb = weights_list[0]
                    for cls in range(C):
                        if total_counts[cls] > 0.0:
                            agg[cls] = agg[cls] / total_counts[cls]
                        else:
                            agg[cls] = first_emb[cls]

                    # Construct new ArrayRecord using template keys; keep other keys if any
                    from collections import OrderedDict
                    from flwr.common import Array

                    new_arrays = OrderedDict()
                    for k, v in first_arrays.items():
                        if k == "embedding.weight":
                            new_arrays[k] = Array(np.asarray(agg))
                        else:
                            # Keep the first reply's value for non-prototype params
                            new_arrays[k] = v

                    arrays = ArrayRecord(new_arrays)
                else:
                    # Fallback: if not prototype weights, use default aggregation
                    arrays = aggregate_arrayrecords(
                        reply_contents,
                        self.weighted_by_key,
                    )
            except Exception:
                # On any unexpected structure, fallback to default aggregation
                arrays = aggregate_arrayrecords(
                    reply_contents,
                    self.weighted_by_key,
                )

            # Aggregate metrics with existing aggregator (weighted by num-examples)
            metrics = self.train_metrics_aggr_fn(
                reply_contents,
                self.weighted_by_key,
            )
        return arrays, metrics

    def configure_evaluate(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        """Configure the next round of federated evaluation."""
        if self.fraction_evaluate == 0.0:
            return []

        num_nodes = int(len(list(grid.get_node_ids())) * self.fraction_evaluate)
        sample_size = max(num_nodes, self.min_evaluate_nodes)
        node_ids, num_total = sample_nodes(grid, self.min_available_nodes, sample_size)
        log(
            INFO,
            "configure_evaluate: Sampled %s nodes (out of %s)",
            len(node_ids),
            len(num_total),
        )

        config["server-round"] = server_round
        record = RecordDict({self.arrayrecord_key: arrays, self.configrecord_key: config})
        return self._construct_messages(record, node_ids, MessageType.EVALUATE)

    def aggregate_evaluate(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> Optional[MetricRecord]:
        """Aggregate MetricRecords in the received Messages."""
        valid_replies, _ = self._check_and_log_replies(replies, is_train=False)

        metrics = None
        if valid_replies:
            reply_contents = [msg.content for msg in valid_replies]

            metrics = self.evaluate_metrics_aggr_fn(
                reply_contents,
                self.weighted_by_key,
            )
        return metrics

    # Bring `start` implementation locally to enable full edit control
    def start(
        self,
        grid: Grid,
        initial_arrays: ArrayRecord,
        num_rounds: int = 3,
        timeout: float = 3600,
        train_config: Optional[ConfigRecord] = None,
        evaluate_config: Optional[ConfigRecord] = None,
        evaluate_fn: Optional[
            Callable[[int, ArrayRecord], Optional[MetricRecord]]
        ] = None,
    ) -> Result:
        """Execute the federated learning strategy (local copy)."""
        log(INFO, "Starting %s strategy:", self.__class__.__name__)
        log_strategy_start_info(
            num_rounds, initial_arrays, train_config, evaluate_config
        )
        self.summary()
        log(INFO, "")

        # Initialize if None
        train_config = ConfigRecord() if train_config is None else train_config
        evaluate_config = ConfigRecord() if evaluate_config is None else evaluate_config
        result = Result()

        import io
        import time

        t_start = time.time()
        if evaluate_fn:
            res = evaluate_fn(0, initial_arrays)
            log(INFO, "Initial global evaluation results: %s", res)
            if res is not None:
                result.evaluate_metrics_serverapp[0] = res

        arrays = initial_arrays

        for current_round in range(1, num_rounds + 1):
            log(INFO, "")
            log(INFO, "[ROUND %s/%s]", current_round, num_rounds)

            train_replies = grid.send_and_receive(
                messages=self.configure_train(
                    current_round,
                    arrays,
                    train_config,
                    grid,
                ),
                timeout=timeout,
            )

            agg_arrays, agg_train_metrics = self.aggregate_train(
                current_round,
                train_replies,
            )

            if agg_arrays is not None:
                result.arrays = agg_arrays
                arrays = agg_arrays
            if agg_train_metrics is not None:
                log(INFO, "\t└──> Aggregated MetricRecord: %s", agg_train_metrics)
                result.train_metrics_clientapp[current_round] = agg_train_metrics

            evaluate_replies = grid.send_and_receive(
                messages=self.configure_evaluate(
                    current_round,
                    arrays,
                    evaluate_config,
                    grid,
                ),
                timeout=timeout,
            )

            agg_evaluate_metrics = self.aggregate_evaluate(
                current_round,
                evaluate_replies,
            )

            if agg_evaluate_metrics is not None:
                log(INFO, "\t└──> Aggregated MetricRecord: %s", agg_evaluate_metrics)
                result.evaluate_metrics_clientapp[current_round] = agg_evaluate_metrics

            if evaluate_fn:
                log(INFO, "Global evaluation")
                res = evaluate_fn(current_round, arrays)
                log(INFO, "\t└──> MetricRecord: %s", res)
                if res is not None:
                    result.evaluate_metrics_serverapp[current_round] = res

        log(INFO, "")
        log(INFO, "Strategy execution finished in %.2fs", time.time() - t_start)
        log(INFO, "")
        log(INFO, "Final results:")
        log(INFO, "")
        for line in io.StringIO(str(result)):
            log(INFO, "\t%s", line.strip("\n"))
        log(INFO, "")

        return result
