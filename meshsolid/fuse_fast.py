"""Optional impeller fuse. Default off: the classic pairwise fuse is unchanged.

``fast=True`` tries one parallel glue boolean. If that is not one valid solid,
the classic fuse is used. Olly's Stage 3 timing is on his PC; see the changelog.
"""
from __future__ import annotations


def _one_solid(shape):
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.TopAbs import TopAbs_SOLID
    from .occ_util import count
    try:
        return bool(shape) and not shape.IsNull() and BRepCheck_Analyzer(shape).IsValid() and count(shape, TopAbs_SOLID) >= 1
    except Exception:
        return False


def _classic(base, tool):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    op = BRepAlgoAPI_Fuse(base, tool)
    op.Build()
    if not op.IsDone():
        raise RuntimeError("classic fuse did not finish")
    return op.Shape()


def _parallel_glue(base, tool):
    from OCP.BOPAlgo import BOPAlgo_Builder, BOPAlgo_GlueShift
    from OCP.TopTools import TopTools_ListOfShape
    args, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
    args.Append(base)
    tools.Append(tool)
    op = BOPAlgo_Builder()
    op.SetArguments(args)
    op.SetTools(tools)
    op.SetRunParallel(True)
    op.SetGlue(BOPAlgo_GlueShift)
    op.Perform()
    if op.HasErrors():
        raise RuntimeError("parallel glue fuse reported errors")
    return op.Shape()


def fuse_shapes(base, tool, fast=False):
    """Fuse ``tool`` onto ``base``. ``fast`` may use a parallel glue boolean, then the classic fuse."""
    if base is None or tool is None:
        raise ValueError("fuse_shapes needs a base shape and a tool shape")
    if fast:
        try:
            shape = _parallel_glue(base, tool)
            if _one_solid(shape):
                return shape, "parallel_glue"
        except Exception:
            pass
    return _classic(base, tool), "classic"
