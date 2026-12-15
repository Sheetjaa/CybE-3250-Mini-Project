"""Training-fitted encoding of full recorded observations, without action targets.

Numeric fields retain their names, values (signed log1p), and presence flags.
String fields use per-field vocabularies with missing and unknown tokens.
Every object/road/block/district is encoded; none are cut off by distance/count.
This module deliberately has no torch dependency so exports only need Pillow.
"""

import json
import math
from pathlib import Path


SCHEMA_VERSION = 1
SECTIONS = ("context", "objects", "roads", "blocks", "districts")
RECORDER_FIELDS = frozenset({
    "actions", "keys_held", "controller", "image", "record_frame", "epoch_ms",
    "elapsed_ms", "width", "height", "source_width", "source_height",
})


def observation_metadata(row):
    """Keep the observation, including the entire world; exclude recorder fields.

    The recorder chooses actions from this observation before stepping physics.
    car.steer is therefore the current physical state, not the chosen action.
    """
    if not isinstance(row.get("world"), dict):
        raise ValueError("Frame has no world metadata; regenerate from full recordings")
    return {key: value for key, value in row.items() if key not in RECORDER_FIELDS}


def split_metadata(metadata):
    """Detach variable entity collections, keeping all remaining nested fields."""
    context = dict(metadata)
    world = dict(context.get("world", {}))
    city = dict(world.get("city", {}))
    result = {"objects": world.pop("objects", [])}
    for key in ("roads", "blocks", "districts"):
        result[key] = city.pop(key, [])
    world["city"] = city
    context["world"] = world
    result["context"] = [context]
    for section, records in result.items():
        if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
            raise ValueError(f"Metadata section {section} must be a list of objects")
    return result


def flatten(value, path=""):
    """Yield typed leaves with unambiguous JSON-pointer paths, including list sizes."""
    if isinstance(value, dict):
        yield path + "/@dict_size", len(value)
        for key, child in sorted(value.items()):
            escaped = key.replace("~", "~0").replace("/", "~1")
            yield from flatten(child, path + "/" + escaped)
    elif isinstance(value, list):
        yield path + "/@list_size", len(value)
        for index, child in enumerate(value):
            yield from flatten(child, path + "/" + str(index))
    elif value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, (int, float)) and not math.isfinite(value):
            raise ValueError(f"Nonfinite metadata value at {path}")
        yield path, value
    else:
        raise ValueError(f"Unsupported metadata value at {path}: {type(value).__name__}")


class WorldSchema:
    """Discover fields/vocabularies using training observations only.

    New string values map to an unknown token. New non-null field paths raise an
    error instead of silently dropping data; fit a new schema and retrain then.
    """

    def __init__(self):
        self.fields = {section: {} for section in SECTIONS}
        self.excluded_paths = {section: set() for section in SECTIONS}

    def driving_schema(self):
        """Exclude recording identity/history and steering persistence shortcuts."""
        schema = self.from_dict(self.to_dict())
        schema.excluded_paths['context'].update({
            '/frame', '/simulation_time_s', '/segment', '/rng_state', '/collisions',
            '/settings/seed', '/world/city/seed', '/car/steer',
        })
        for section, paths in schema.excluded_paths.items():
            for path in paths:
                schema.fields[section].pop(path, None)
        return schema

    def observe(self, metadata):
        for section, records in split_metadata(metadata).items():
            fields = self.fields[section]
            for record in records:
                for path, value in flatten(record):
                    field = fields.setdefault(path, {"numeric": False, "categories": set()})
                    if isinstance(value, str):
                        field["categories"].add(value)
                    elif value is not None:
                        field["numeric"] = True

    @classmethod
    def fit(cls, observations):
        schema = cls()
        for metadata in observations:
            schema.observe(metadata)
        return schema

    def to_dict(self):
        return {"version": SCHEMA_VERSION,
                "excluded_paths": {section: sorted(paths) for section, paths in self.excluded_paths.items()},
                "sections": {
            section: {path: {"numeric": field["numeric"],
                             "categories": sorted(field["categories"])}
                      for path, field in sorted(fields.items())}
            for section, fields in self.fields.items()}}

    @classmethod
    def from_dict(cls, data):
        if data.get("version") != SCHEMA_VERSION or set(data.get("sections", {})) != set(SECTIONS):
            raise ValueError("Unsupported world metadata schema")
        schema = cls()
        schema.excluded_paths = {section: set(data.get('excluded_paths', {}).get(section, []))
                                 for section in SECTIONS}
        schema.fields = {
            section: {path: {"numeric": field["numeric"], "categories": set(field["categories"])}
                      for path, field in fields.items()}
            for section, fields in data["sections"].items()}
        return schema

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def layout(self, section):
        fields = self.fields[section]
        numeric = [path for path in sorted(fields) if fields[path]["numeric"]]
        categorical = [path for path in sorted(fields) if fields[path]["categories"]]
        vocabularies = {}
        offset = 0
        for path in categorical:
            # Each field has its own missing and unknown tokens.
            vocabularies[path] = (offset, {value: offset + 2 + index
                                         for index, value in enumerate(sorted(fields[path]["categories"]))})
            offset += len(fields[path]["categories"]) + 2
        return numeric, categorical, vocabularies, offset

    def encode(self, metadata):
        """Return variable-length numeric/categorical matrices as Python lists."""
        result = {}
        for section, records in split_metadata(metadata).items():
            numeric_paths, category_paths, vocabularies, _ = self.layout(section)
            numbers, categories = [], []
            for record in records:
                leaves = {path: value for path, value in flatten(record)
                          if path not in self.excluded_paths[section]}
                unknown = [path for path, value in leaves.items()
                           if path not in self.fields[section] and value is not None]
                if unknown:
                    raise ValueError(f"New metadata fields in {section}: {unknown[:5]}; "
                                     "re-export with a training schema covering these fields")
                numeric_row = []
                for path in numeric_paths:
                    value = leaves.get(path)
                    present = isinstance(value, (int, float))
                    numeric_row.extend([math.copysign(math.log1p(abs(value)), value)
                                        if present else 0.0, float(present)])
                for path, value in leaves.items():
                    field = self.fields[section].get(path)
                    if field is None or value is None:
                        continue
                    if isinstance(value, str) and not field["categories"]:
                        raise ValueError(f"New string type at {section}:{path}; re-export and retrain")
                    if isinstance(value, (int, float)) and not field["numeric"]:
                        raise ValueError(f"New numeric type at {section}:{path}; re-export and retrain")
                category_row = []
                for path in category_paths:
                    value = leaves.get(path)
                    offset, vocabulary = vocabularies[path]
                    category_row.append(vocabulary.get(value, offset + 1)
                                        if isinstance(value, str) else offset)
                numbers.append(numeric_row)
                categories.append(category_row)
            result[section] = dict(numeric=numbers, categorical=categories,
                                   numeric_width=2 * len(numeric_paths),
                                   categorical_width=len(category_paths))
        return result
