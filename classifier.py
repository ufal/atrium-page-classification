import datetime
import os

import numpy as np
import torch
from PIL import Image  # Added Image to imports
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# import timm
# from timm.data import resolve_data_config
# from transformers import TimmWrapperModel, TimmWrapperImageProcessor
# REVIEW FIX (Nit I): removed duplicated imports (torch / numpy / DataLoader
# were each imported twice in the original).
from transformers import AutoImageProcessor, AutoModelForImageClassification

from page_inputs import flatten_on_white


def custom_collate(batch: list) -> dict:
    """
    Custom collate function to filter out None entries from the batch
    and efficiently handle one-hot encoded labels.
    """
    # Filter out None entries
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None, None

    # Extract pixel_values and labels separately
    pixel_values = []
    labels = []

    for item in batch:
        pixel_values.append(item["pixel_values"])
        if item["label"] is not None:
            labels.append(item["label"])

    # Stack pixel_values (assuming they're already tensors from transforms)
    if len(pixel_values) > 0:
        pixel_values = torch.stack(pixel_values)
    else:
        pixel_values = torch.tensor([])

    # Convert one-hot encoded labels efficiently
    if len(labels) > 0:
        # Handle one-hot encoded labels
        processed_labels = []

        for label in labels:
            if isinstance(label, torch.Tensor):
                processed_labels.append(label)
            elif isinstance(label, np.ndarray):
                # Convert numpy array to tensor
                processed_labels.append(torch.from_numpy(label))
            elif isinstance(label, (list, tuple)):
                # Convert list/tuple to tensor
                processed_labels.append(torch.tensor(label))
            else:
                # Single value - assume it's a class index, convert to one-hot if needed
                processed_labels.append(torch.tensor(label))

        # Stack all labels into a single tensor
        # This creates a 2D tensor where each row is a one-hot vector
        labels = torch.stack(processed_labels).float()  # Use float for one-hot encodings
    else:
        labels = torch.tensor([])

    return {"pixel_values": pixel_values, "labels": labels}


def inference_collate(batch: list):
    """`custom_collate` for inference: also returns the dataset indices of the images that loaded.

    `custom_collate` drops an image that failed to load, so a batch can hold fewer images than were
    asked for. With these indices `infer_dataloader` pairs each prediction with its own file; pairing
    by position used to shift every later prediction onto the wrong file. The Trainer keeps
    `custom_collate`, whose keys become model arguments.
    """
    indices = [item["index"] for item in batch if item is not None]
    collated = custom_collate(batch)
    if isinstance(collated, tuple):  # (None, None): no image of the batch loaded
        return collated
    collated["indices"] = indices
    return collated


def topn_pairs(probabilities: torch.Tensor, top_n: int) -> list:
    """The `top_n` best (class index, score) pairs of one row of softmax probabilities, best first.

    The scores are renormalised over the best max(top_n, 2) classes, then the first `top_n` are
    kept, as the service always did: renormalised over one class, every top-1 score was 1.0.
    """
    k = min(max(top_n, 2), probabilities.shape[-1])
    probs, indices = torch.topk(probabilities, k, dim=-1)
    probs = probs / probs.sum()
    return list(zip(indices.tolist(), probs.tolist()))[:top_n]


class ImageClassifier:
    # REVIEW FIX (Minor I): default store_dir corrected from the typo
    # "./chekcpoint" to "./checkpoint", matching config.txt FOLDER_CPOINTS and
    # avoiding a stray misspelled cache directory (service/inference.py
    # constructs ImageClassifier without store_dir, so it relied on this default).
    def __init__(self, checkpoint: str, num_labels: int, store_dir: str = "./checkpoint"):
        """
        Initialize the image classifier with the specified checkpoint.
        """
        # --- REFINED: Comprehensive hardware acceleration check ---
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.model_name = checkpoint

        if checkpoint.startswith("timm"):
            self.model = AutoModelForImageClassification.from_pretrained(
                checkpoint,
                num_labels=num_labels,
                cache_dir=store_dir,
                ignore_mismatched_sizes=True,
            ).to(self.device)

            # print(self.model.config)

            image_size = self.model.config.pretrained_cfg["input_size"][
                -1
            ]  # For timm models, input_size is [batch_size, channels, height, width]
            image_mean = self.model.config.pretrained_cfg["mean"]
            image_std = self.model.config.pretrained_cfg["std"]
            self.processor = None

        else:
            self.model = AutoModelForImageClassification.from_pretrained(
                checkpoint,
                num_labels=num_labels,
                cache_dir=store_dir,
                ignore_mismatched_sizes=True,
            ).to(self.device)
            # use_fast=False: the slow (PIL) processor the models were trained and published with.
            # Left unset, transformers picks it too but warns on every load.
            self.processor = AutoImageProcessor.from_pretrained(checkpoint, use_fast=False)
            image_size = self.processor.size["height"]
            image_mean = self.processor.image_mean
            image_std = self.processor.image_std

        # The evaluation transforms the models were trained and published with.
        self.eval_transforms = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=image_mean, std=image_std),
            ]
        )

    def preprocess_image(self, image_input) -> torch.Tensor:
        """
        Preprocess a single image for inference.
        """
        if isinstance(image_input, Image.Image):
            image = image_input
        else:
            # Assume it is a string path
            image = Image.open(image_input)
        image = flatten_on_white(image)  # transparency on white, as the service does (page_inputs)
        tensor = self.eval_transforms(image).unsqueeze(0).to(self.device)
        return tensor

    def infer(self, image_input) -> int:
        """
        Perform inference on a single image.
        """
        self.model.eval()
        with torch.no_grad():
            inputs = self.preprocess_image(image_input)
            outputs = self.model(pixel_values=inputs)
            logits = outputs.logits
            predicted_class_idx = logits.argmax(-1).item()
            return predicted_class_idx

    def top_n_predictions(self, image_input, top_n: int = 1) -> list:
        """
        Perform inference and return top-N predictions with normalized probabilities.
        """
        self.model.eval()
        with torch.no_grad():
            inputs = self.preprocess_image(image_input)
            outputs = self.model(pixel_values=inputs)
            logits = outputs.logits
            probabilities = torch.nn.functional.softmax(logits, dim=-1)
        return topn_pairs(probabilities[0], top_n)

    def create_dataloader(self, image_paths: list, batch_size: int, ignored_paths: list = None) -> DataLoader:
        """
        Turn an input list of image paths into a DataLoader without labels.
        """
        dataset = ImageDataset(image_paths, transform=self.eval_transforms, ignored_paths=ignored_paths)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=inference_collate)
        print(
            f"Dataloader of directory dataset is ready:\t{len(image_paths)} images split into {len(dataloader)} batches of size {batch_size}"
        )
        return dataloader

    def infer_dataloader(self, dataloader, top_n: int, raw: bool = False) -> (list, list):
        """
        Perform inference on a DataLoader, optionally with top-N predictions.

        Both lists are aligned with the dataset: item i belongs to the dataset's i-th image, and is
        None when that image could not be read. Each prediction is a list of (class index, score)
        pairs, best first, for every `top_n` (see `topn_pairs`).
        """
        self.model.eval()
        n_items = len(dataloader.dataset)
        predictions = [None] * n_items
        raw_scores = [None] * n_items
        n_pred = 0

        start_time = datetime.datetime.now()
        print(f"\tProcessing of {len(dataloader)} batches started at\t{start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        with torch.no_grad():
            for ib, batch in enumerate(dataloader):
                # Check if batch is None or the tuple (None, None) returned by custom_collate
                if batch is None or (isinstance(batch, tuple) and batch[0] is None):
                    print(f"Skipping batch {ib}: No valid images loaded.")
                    continue  # Skip this loop iteration

                inputs = batch["pixel_values"]
                outputs = self.model(pixel_values=inputs.to(self.device))
                logits = outputs.logits

                probabilities = torch.nn.functional.softmax(logits, dim=-1)
                # A loader without inference_collate has no indices; its batches are positional.
                indices = batch.get("indices") or range(n_pred, n_pred + len(probabilities))
                for index, row in zip(indices, probabilities):
                    predictions[index] = topn_pairs(row, top_n)
                    raw_scores[index] = row.tolist()
                n_pred += len(probabilities)

                if ib % 50 == 0:
                    elapsed_minutes = (datetime.datetime.now() - start_time).total_seconds() / 60
                    print(f"{ib}-th batch\t\tProcessed {n_pred} images in\t{elapsed_minutes:.2f} min")

        end_time = datetime.datetime.now()
        total_minutes = (end_time - start_time).total_seconds() / 60

        if n_pred < n_items:
            print(f"\tWARNING: {n_items - n_pred} of {n_items} images could not be read and have no prediction.")

        # REVIEW FIX (Minor B): guard against an empty prediction set (every
        # batch skipped because all images were unreadable).  The original
        # divided by len(predictions) unconditionally → ZeroDivisionError.
        if n_pred == 0:
            print("\tWARNING: no images were successfully processed (all batches skipped).")
            return predictions, (None if not raw else raw_scores)

        avg_seconds_per_image = (end_time - start_time).total_seconds() / n_pred

        print(
            f"\tProcessing of {len(dataloader)} batches ({n_pred} images) finished at\t{end_time.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        print(f"\tTotal time: {total_minutes:.2f} min\n\tAverage time: {avg_seconds_per_image:.4f} sec/img")

        raw_scores = None if not raw else raw_scores
        return predictions, raw_scores

    def save_model(self, save_directory: str):
        """
        Save the fine-tuned model and processor to the specified directory.
        """
        if not os.path.exists(save_directory):
            os.makedirs(save_directory)
        self.model.save_pretrained(save_directory)
        if self.processor is not None:
            self.processor.save_pretrained(save_directory)
        print(f"Model and processor saved to {save_directory}")

    def load_model(self, load_directory: str):
        """
        Load a fine-tuned model and processor from the specified directory.
        """
        self.processor = AutoImageProcessor.from_pretrained(load_directory, use_fast=False)
        self.model = AutoModelForImageClassification.from_pretrained(load_directory).to(self.device)
        print(f"Model and processor loaded from {load_directory}")

    def load_from_hub(self, repo_id: str, revision: str = "main"):
        """
        Load a model and its processor from the Hugging Face Hub.

        Args:
            repo_id (str): The name of the repository on the Hugging Face Hub.
            revision (str, optional): The revision of the repository to load. Defaults to "main".

        Returns:
            model: The loaded model.
            processor: The loaded processor.
        """
        print(f"Accessing the Hugging Face Hub repository {repo_id}, revision {revision}...")

        # On this classifier's device, as every other load puts it: left on the CPU, the model
        # failed each inference on a GPU node ("Input type (torch.cuda.FloatTensor) and weight
        # type (torch.FloatTensor) should be the same"), and the "all" ensemble went on with the
        # models that had loaded from local copies (atrium-digital-convert#5, 2026-10-14).
        model = AutoModelForImageClassification.from_pretrained(
            repo_id,
            revision=revision,
            num_labels=self.model.config.num_labels,  # ← pass through num_labels
            ignore_mismatched_sizes=True,  # ← allow head size mismatch
        ).to(self.device)
        processor = AutoImageProcessor.from_pretrained(repo_id, revision=revision, use_fast=False)

        self.model, self.processor = model, processor
        print(f"Model and processor loaded from the Hugging Face Hub: {repo_id}")


class ImageDataset(Dataset):
    def __init__(self, image_paths: list, image_labels: list = None, transform=None, ignored_paths: list = None):
        self.image_paths = image_paths
        self.image_labels = image_labels
        self.transform = transform

        if ignored_paths is not None:
            # Filter out ignored paths
            self.image_paths = [path for path in image_paths if path not in ignored_paths]
            if image_labels is not None:
                self.image_labels = [
                    label for path, label in zip(image_paths, image_labels) if path not in ignored_paths
                ]

        self.known = True

        if image_labels is None:
            self.known = False

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        try:
            image = flatten_on_white(Image.open(image_path))
            if self.transform:
                image = self.transform(image)

            # Handle one-hot encoded labels - don't try to convert to scalar
            label = self.image_labels[idx] if self.known else None
            # Keep the one-hot encoding as is - the collate function will handle tensor conversion

            # `index` lets inference_collate tell which images of a batch loaded.
            return {"pixel_values": image, "label": label, "index": idx}
        except Exception as e:
            print(image_path, e)
            return None
