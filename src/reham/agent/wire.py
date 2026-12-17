"""Model-visible prompt, schema and digest. Importable by the offline run auditor."""
import hashlib
import json

_STATUS = {"exec": "execute", "meas": "measure", "done": "finish", "block": "blocked"}
FORMAT_NAME = "reham_action_batch"
INSTRUCTIONS = """Control the robot from the task, current upright RGB images, measured pose and execution evidence.
Identify the requested category, qualifiers and count. Distinguish lookalikes by shape, function and color.
Give similar items distinct, stable names. Count each once across views. For multiple targets, track what
remains and skip items already in place unless they move or need correction.
Plan a useful batch. Decide object identity, grip pose, approach, contact, lift, release and retreat explicitly.
Old plans describe intent. Recheck what moved in the current views. Refresh measurements for moved objects.
Use context.budget.steps_remaining and recent segment_history action counts to budget motion, recovery,
placement and release. Reasoning, measurements and planning consume no robot steps. Respect separate
wall and call limits when set.

Return one JSON object with all fields {s, why, meas, ops, boxes}. State the decisive observation briefly in why.
s=exec has 1..24 ops lines and 0..8 meas lines. Inline measurements run on this exposure before the first motion.
s=meas has 1..8 meas lines, empty ops, and returns measurements for your next decision.
s=done requests completion. s=block means no useful recovery remains. Both have empty meas and ops.
boxes is null to retain the previous exclusions. Only exec may set {"c":clearance_m,"b":[[x0,y0,z0,x1,y1,z1]]}
with 0..4 optional world boxes for transit and 0..0.20 m clearance. Empty b clears boxes.
Protocol errors reject the entire draft before any action. Correct the indicated line.

Use camera names from geometry.cameras. Measure displayed image pixels, integer centres, u right and v down.
Use "id: VIEW u,v" for a point, or "id: KIND VIEW [u,v] [box=x0,y0,x1,y1] [q=text]". Brackets mean optional.
Use a unique short id. A point needs a visible material pixel. A surface needs a query, pixel or region.
A segment needs a short text query and no pixel. The box excludes its right and bottom edges.
q=text requests mask evidence. Without a query use calibrated depth. Measured local_geometry describes
only the visible patch. Check cross-view agreement and occlusion before relying on a value.
When a measurement fails, try a different view or material pixel if it would change the plan. Missing data
leaves the relation unverified. A view showing only the room cannot confirm the state of the workspace.
Use "id: inspect point VIEW u,v" for evidence without creating an anchor.

Each ops line is one segment. Use 1..3 alternatives for the same action separated by " | ".
Append obj=name once for the segment object, then optionally @obs, @held or @rel for a visual checkpoint
(observe, verify grasp, verify release). Append =name to a checkpoint to track another object.
Any checkpoint or interruption pauses the queue. Review current RGB and revise the remaining intent.
Motion syntax "T|C [d|a] TARGET [ROT]". Choose T for free-space TRACE transit, C for local contact.
The grip site position is in world metres. x,y,z is absolute. d means world displacement from measured
segment entry. a is a contact approach displacement. Transit envelope 1 m / 3.15 rad. Contact .08 m / .5 rad.
For absolute moves use @id+dx,dy,dz to use a measured point with a world offset within .50 m per axis.
Use only a current point request or an id listed in active_anchors. An invalid measurement blocks its dependent
alternatives. measured_anchors is historical evidence. Use separate meas when results change the strategy.
ROT omitted or keep holds entry orientation. down0 is the calibrated vertical hand heading.
downYaw rotates down0 about world +Z by Yaw degrees, e.g. down90. q=w,x,y,z is an absolute unit hand quaternion.
robot_pose_wxyz gives grip xyz, hand quaternion and closure fraction. Use geometry.gripper in metres.
Align jaw_axis_hand across a grasp that fits the open gap. Some pads advance along approach_axis_hand
as they close. When supplied, max_tip_ahead_of_grip_site_during_closing_m gives the full tip reach from
the grip site. Allow for that sweep above hard supports while keeping the pads on the object.
Motion keeps the commanded gripper state. Other lines are open, close, or wait N for 1..120 control steps.
Do not mix these with motion alternatives. Avoid unnecessary waits. Account for the arm, palm, and carried load.
Example ops ["T @p+0,0,.06 down0 obj=cup","C @p+0,0,.01 obj=cup","close obj=cup","C d 0,0,.04 obj=cup @held"].

Arrival or a settled gap alone does not prove grasp, placement or release. Check close_check, thin_check
and grip_lost against the images. Start a lift gently with C and check that the object rises with the pads.
After a stop compare the measured pose with the target. If progress stalls or reverses, change the approach,
grasp or route, or work on another reachable target. At a joint limit, hand_motion_toward_limit identifies
the direction to avoid. Back away or reorient.

Before done, recount the requested items across views, including any now hidden. Check full seating,
stability, release and hand clearance. For placement on a named surface, aim for a clear patch where that
surface supports the object directly. For a lifted end state check the object's lowest point above its
former support. At finish_settle_review use the latest images and checklist to correct errors or confirm
with done."""


def _object(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def _nullable(schema):
    return {"anyOf": [schema, {"type": "null"}]}


def _string(limit=64):
    return {"type": "string", "minLength": 1, "maxLength": limit}


def _vector_schema(size):
    return {"type": "array", "items": {"type": "number"}, "minItems": size, "maxItems": size}


def harness_schema():
    line = {"type": "string", "minLength": 1}
    boxes = _object({"c": {"type": "number", "minimum": 0, "maximum": .2},
                     "b": {"type": "array", "items": _vector_schema(6), "maxItems": 4}})
    return _object({"s": {"type": "string", "enum": list(_STATUS)}, "why": _string(500),
                    "meas": {"type": "array", "items": line, "maxItems": 8},
                    "ops": {"type": "array", "items": line, "maxItems": 24}, "boxes": _nullable(boxes)})


def protocol_hash():
    data = json.dumps([INSTRUCTIONS, harness_schema()], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()
