from __future__ import annotations

from typing import Any


def _object_name(obj: Any) -> str:
    return str(getattr(obj, "name", ""))


def _object_type_name(obj: Any) -> str:
    obj_type = getattr(obj, "type", None)
    return str(getattr(obj_type, "name", obj_type or ""))


def _matches_object_type(obj: Any, object_type: str) -> bool:
    object_type = object_type.lower()
    return (
        object_type in _object_name(obj).lower()
        or object_type == _object_type_name(obj).lower()
        or object_type in _object_type_name(obj).lower()
    )


def _xy_from_state_object(state: Any, obj: Any) -> dict[str, Any]:
    result = {
        "name": _object_name(obj),
        "type": _object_type_name(obj),
        "x": state.get(obj, "x"),
        "y": state.get(obj, "y"),
    }
    type_features = getattr(state, "type_features", {})
    for feature in type_features.get(obj.type, []):
        if feature not in result:
            result[feature] = state.get(obj, feature)
    return result


def get_objects_by_type(state: Any, object_type: str) -> list[Any]:
    """Return all objects of a given type/name from a KinDER object-centric state.

    This is intentionally defensive because KinDER's object-centric state API may
    expose objects differently across versions.
    """
    if hasattr(state, "get_objects_by_type"):
        return list(state.get_objects_by_type(object_type))

    if hasattr(state, "data") and isinstance(state.data, dict):
        return [
            _xy_from_state_object(state, obj)
            for obj in state.data
            if _matches_object_type(obj, object_type)
        ]

    if hasattr(state, "objects"):
        objects = state.objects
        if isinstance(objects, dict):
            return [
                obj
                for obj_name, obj in objects.items()
                if object_type.lower() in str(obj_name).lower()
                or _matches_object_type(obj, object_type)
            ]
        return [obj for obj in objects if _matches_object_type(obj, object_type)]

    matched: list[Any] = []
    for name in dir(state):
        if name.startswith("_"):
            continue
        value = getattr(state, name)
        if object_type.lower() in name.lower():
            if isinstance(value, list):
                matched.extend(value)
            else:
                matched.append(value)

    return matched


def get_first_object_by_type(state: Any, object_type: str) -> Any:
    objects = get_objects_by_type(state, object_type)
    if not objects:
        raise ValueError(f"No object found for type/name: {object_type}")
    return objects[0]


def get_xy(obj: Any) -> tuple[float, float]:
    """Extract x,y coordinates from a KinDER object or object dict."""
    if hasattr(obj, "x") and hasattr(obj, "y"):
        return float(obj.x), float(obj.y)

    if isinstance(obj, dict):
        return float(obj["x"]), float(obj["y"])

    raise TypeError(f"Could not extract x,y from object: {obj}")


def get_feature(state: Any, obj: Any, feature: str) -> float:
    if isinstance(obj, dict):
        return float(obj[feature])
    return float(state.get(obj, feature))


def object_size(state: Any, obj: Any) -> tuple[float, float]:
    return get_feature(state, obj, "width"), get_feature(state, obj, "height")


def object_center_xy(state: Any, obj: Any) -> tuple[float, float]:
    x, y = get_xy(obj)
    width, height = object_size(state, obj)
    return x + 0.5 * width, y + 0.5 * height


def robot_xy(state: Any) -> tuple[float, float]:
    return get_xy(get_first_object_by_type(state, "robot"))


def robot_vacuum(state: Any) -> float:
    robot = get_first_object_by_type(state, "robot")
    return get_feature(state, robot, "vacuum")


def target_block_xy(state: Any) -> tuple[float, float]:
    return get_xy(get_first_object_by_type(state, "target_block"))


def target_block_center_xy(state: Any) -> tuple[float, float]:
    obj = get_first_object_by_type(state, "target_block")
    return object_center_xy(state, obj)


def target_block_top_y(state: Any) -> float:
    obj = get_first_object_by_type(state, "target_block")
    _x, y = get_xy(obj)
    _width, height = object_size(state, obj)
    return y + height


def target_surface_xy(state: Any) -> tuple[float, float]:
    return get_xy(get_first_object_by_type(state, "target_surface"))


def target_surface_center_xy(state: Any) -> tuple[float, float]:
    obj = get_first_object_by_type(state, "target_surface")
    return object_center_xy(state, obj)


def object_bounds(
    state: Any,
    obj: Any,
) -> tuple[float, float, float, float]:
    x, y = get_xy(obj)
    width, height = object_size(state, obj)
    return x, x + width, y, y + height


def obstruction_bounds(
    state: Any,
    index: int = 0,
) -> tuple[float, float, float, float]:
    obstructions = get_objects_by_type(state, "obstruction")
    if not obstructions:
        obstructions = get_objects_by_type(state, "rectangle")
    if index >= len(obstructions):
        raise IndexError(f"Requested obstruction {index}, found {len(obstructions)}")
    return object_bounds(state, obstructions[index])


def target_surface_bounds(state: Any) -> tuple[float, float, float, float]:
    return object_bounds(state, get_first_object_by_type(state, "target_surface"))


def target_block_bounds(state: Any) -> tuple[float, float, float, float]:
    return object_bounds(state, get_first_object_by_type(state, "target_block"))


def obstruction_xy(state: Any, index: int = 0) -> tuple[float, float]:
    obstructions = get_objects_by_type(state, "obstruction")
    if not obstructions:
        # In some pretty_str outputs, obstruction is a rectangle named obstruction0.
        obstructions = get_objects_by_type(state, "rectangle")
    if index >= len(obstructions):
        raise IndexError(f"Requested obstruction {index}, found {len(obstructions)}")
    return get_xy(obstructions[index])


def obstruction_center_xy(state: Any, index: int = 0) -> tuple[float, float]:
    obstructions = get_objects_by_type(state, "obstruction")
    if not obstructions:
        obstructions = get_objects_by_type(state, "rectangle")
    if index >= len(obstructions):
        raise IndexError(f"Requested obstruction {index}, found {len(obstructions)}")
    return object_center_xy(state, obstructions[index])


def obstruction_top_y(state: Any, index: int = 0) -> float:
    obstructions = get_objects_by_type(state, "obstruction")
    if not obstructions:
        obstructions = get_objects_by_type(state, "rectangle")
    if index >= len(obstructions):
        raise IndexError(f"Requested obstruction {index}, found {len(obstructions)}")
    _x, y = get_xy(obstructions[index])
    _width, height = object_size(state, obstructions[index])
    return y + height


def robot_downward_tool_offset(state: Any) -> float:
    """Distance from robot center to the downward-facing suction contact point."""
    robot = get_first_object_by_type(state, "robot")
    arm_joint = get_feature(state, robot, "arm_joint")
    gripper_width = get_feature(state, robot, "gripper_width")
    return arm_joint + 1.5 * gripper_width
