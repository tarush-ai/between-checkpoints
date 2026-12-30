"""Paired lesions and continuous profiles for sharing and branch comparisons."""
import torch as t

from . import edits
from .geometry import subsets
from .guard import require, finite, on_device


def profile(reference, singles, joint, *, floor, equivalence):
    """Leading dimensions are held items. Last axes are lesion(s), then task.
    Loss orientation. joint[...,i,j,k] includes both lesions i and j on task k.
    """
    finite(reference, singles, joint)
    size = singles.shape[-2]
    require(singles.shape[:-2] == reference.shape[:-1] and singles.shape[-1] == reference.shape[-1]
            and joint.shape == (*reference.shape[:-1], size, size, reference.shape[-1])
            and floor > 0 and equivalence > 0, "lesion grid")
    role = singles-reference.unsqueeze(-2)
    conditional = joint-singles.unsqueeze(-2)
    interaction = conditional-role.unsqueeze(-3)
    selective = (role[..., :, :, None] > floor) & (role[..., :, None, :].abs() < equivalence)
    double = selective.unsqueeze(-3) & selective.transpose(-1, -2).unsqueeze(-4)
    return dict(role=role, joint=joint-reference[..., None, None, :],
                second_given_first=conditional, nonadditive=interaction,
                double_dissociation=double, direction="lesion loss minus intact")


def interference(single_loss, paired_loss, private_loss, private_single):
    """I[i,j] for concurrent cues. Do not infer training transfer from a lesion."""
    finite(single_loss, paired_loss, private_loss, private_single)
    require(paired_loss.shape == private_loss.shape == (*single_loss.shape, single_loss.shape[-1])
            and private_single.shape == single_loss.shape, "cue grid")
    delta = paired_loss-single_loss[..., None]
    private = private_loss-private_single[..., None]
    return dict(interference=delta, private=private, excess=delta-private)


def coalition(state, bank, group, layer, site, energy, *, dose="1", full=False):
    """Independent calibration energy names the leader. Do not select by held loss."""
    finite(energy)
    on_device(bank["ids"].device, energy)
    require(len(group) >= 2 and energy.shape == (len(group),) and (energy >= 0).all(),
            "independent member energies")
    leader = group[int(energy.argmax())]
    roster = subsets(group)[1:]
    names = {s: ",".join(map(str, s)) for s in roster}
    programs = {names[s]: [dict(layer=layer, port="product", indices=list(s),
                               site=site, dose=dose, kind="zero")] for s in roster}
    result = edits.compare(state, bank, programs, {}, full=full)
    effects = {s: result["arms"][names[s]]["effects"]["utility"] for s in roster}
    rest = tuple(j for j in group if j != leader)
    total, first, remainder = effects[tuple(group)], effects[(leader,)], effects[rest]
    additive = t.stack([effects[(j,)] for j in group]).sum(0)
    return dict(**result, energy=energy, leader=leader, group_effect=total,
                leader_effect=first, remainder=remainder, excess_over_singles=total-additive,
                conditional_leader=total-remainder, interaction=total-first-remainder,
                nonadditive={names[s]: effects[s]-t.stack([effects[(j,)] for j in s]).sum(0)
                             for s in roster})


def vulnerability(intact, changed, reference_lesions, changed_lesions):
    """Same lesion on a released branch versus its unmodified continuation, in loss units."""
    finite(intact, changed, reference_lesions, changed_lesions)
    require(intact.shape == changed.shape and reference_lesions.shape == changed_lesions.shape
            and reference_lesions.shape[:-1] == intact.shape, "branch pairing")
    a, b = reference_lesions-intact[..., None], changed_lesions-changed[..., None]
    return dict(deficit=changed-intact, before=a, after=b, vulnerability_change=b-a)
