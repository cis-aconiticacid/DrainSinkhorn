"""Verbatim copies of the OTA label-assignment code this capture depends on.

Sources (all Apache-2.0):
  * OTA  (Megvii-BaseDetection/OTA @ 2c85b4d0f9031396854aae969330dde2ab5eacbd)
    playground/detection/coco/ota.res50.fpn.coco.800size.1x/fcos.py
      - get_ious_and_iou_loss            (copied unchanged)
      - SinkhornDistance                 (copied unchanged)
      - FCOS.get_ground_truth, loop body (copied; see ADAPTED markers)
  * cvpods (Megvii-BaseDetection/cvpods @ 2deea5dc659371318c8a570c644201d913a83027)
      - cvpods/modeling/losses/focal_loss.py: sigmoid_focal_loss(_jit)   (unchanged)
      - cvpods/modeling/box_regression.py:    Shift2BoxTransform.get_deltas (unchanged)

The only edits to the loop body are marked "ADAPTED": cvpods `Instances`/`Boxes`
objects are replaced by plain tensors, the per-image body is lifted out of the
`for ... in zip(...)` loop and split at the Sinkhorn call (build_problem /
assign_from_plan, recombined in assign_one_image), `torch.arange(num_anchor)[fg_mask]`
gets `fg_mask.cpu()` (torch>=2 refuses a CUDA mask on a CPU tensor), and the raw
Sinkhorn outputs are returned so that they can be saved as the reference.
"""
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------
# cvpods/modeling/losses/focal_loss.py (unchanged)
# --------------------------------------------------------------------------
def sigmoid_focal_loss(
    logits,
    targets,
    alpha: float = -1,
    gamma: float = 2,
    reduction: str = "none",
):
    p = torch.sigmoid(logits)
    ce_loss = F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none"
    )
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    if reduction == "mean":
        loss = loss.mean()
    elif reduction == "sum":
        loss = loss.sum()

    return loss


sigmoid_focal_loss_jit = torch.jit.script(
    sigmoid_focal_loss
)  # type: torch.jit.ScriptModule


# --------------------------------------------------------------------------
# cvpods/modeling/box_regression.py (unchanged)
# --------------------------------------------------------------------------
class Shift2BoxTransform(object):
    def __init__(self, weights):
        self.weights = weights

    def get_deltas(self, shifts, boxes):
        assert isinstance(shifts, torch.Tensor), type(shifts)
        assert isinstance(boxes, torch.Tensor), type(boxes)

        deltas = torch.cat((shifts - boxes[..., :2], boxes[..., 2:] - shifts),
                           dim=-1) * shifts.new_tensor(self.weights)
        return deltas


# --------------------------------------------------------------------------
# OTA fcos.py: get_ious_and_iou_loss (unchanged)
# --------------------------------------------------------------------------
@torch.no_grad()
def get_ious_and_iou_loss(inputs,
                          targets,
                          weight=None,
                          box_mode="xyxy",
                          loss_type="iou",
                          reduction="none"):
    if box_mode == "ltrb":
        inputs = torch.cat((-inputs[..., :2], inputs[..., 2:]), dim=-1)
        targets = torch.cat((-targets[..., :2], targets[..., 2:]), dim=-1)
    elif box_mode != "xyxy":
        raise NotImplementedError

    eps = torch.finfo(torch.float32).eps

    inputs_area = (inputs[..., 2] - inputs[..., 0]).clamp_(min=0) \
        * (inputs[..., 3] - inputs[..., 1]).clamp_(min=0)
    targets_area = (targets[..., 2] - targets[..., 0]).clamp_(min=0) \
        * (targets[..., 3] - targets[..., 1]).clamp_(min=0)

    w_intersect = (torch.min(inputs[..., 2], targets[..., 2])
                   - torch.max(inputs[..., 0], targets[..., 0])).clamp_(min=0)
    h_intersect = (torch.min(inputs[..., 3], targets[..., 3])
                   - torch.max(inputs[..., 1], targets[..., 1])).clamp_(min=0)

    area_intersect = w_intersect * h_intersect
    area_union = targets_area + inputs_area - area_intersect
    ious = area_intersect / area_union.clamp(min=eps)

    if loss_type == "iou":
        loss = -ious.clamp(min=eps).log()
    elif loss_type == "linear_iou":
        loss = 1 - ious
    elif loss_type == "giou":
        g_w_intersect = torch.max(inputs[..., 2], targets[..., 2]) \
            - torch.min(inputs[..., 0], targets[..., 0])
        g_h_intersect = torch.max(inputs[..., 3], targets[..., 3]) \
            - torch.min(inputs[..., 1], targets[..., 1])
        ac_uion = g_w_intersect * g_h_intersect
        gious = ious - (ac_uion - area_union) / ac_uion.clamp(min=eps)
        loss = 1 - gious
    else:
        raise NotImplementedError
    if weight is not None:
        loss = loss * weight.view(loss.size())
        if reduction == "mean":
            loss = loss.sum() / max(weight.sum().item(), eps)
    else:
        if reduction == "mean":
            loss = loss.mean()
    if reduction == "sum":
        loss = loss.sum()

    return ious, loss


# --------------------------------------------------------------------------
# OTA fcos.py: SinkhornDistance (unchanged)
# --------------------------------------------------------------------------
class SinkhornDistance(torch.nn.Module):
    def __init__(self, eps=1e-3, max_iter=100, reduction='none'):
        super(SinkhornDistance, self).__init__()
        self.eps = eps
        self.max_iter = max_iter
        self.reduction = reduction

    def forward(self, mu, nu, C):
        u = torch.ones_like(mu)
        v = torch.ones_like(nu)

        # Sinkhorn iterations
        for i in range(self.max_iter):
            v = self.eps * \
                (torch.log(
                    nu + 1e-8) - torch.logsumexp(self.M(C, u, v).transpose(-2, -1), dim=-1)) + v
            u = self.eps * \
                (torch.log(
                    mu + 1e-8) - torch.logsumexp(self.M(C, u, v), dim=-1)) + u

        U, V = u, v
        # Transport plan pi = diag(a)*K*diag(b)
        pi = torch.exp(
            self.M(C, U, V)).detach()
        # Sinkhorn distance
        cost = torch.sum(
            pi * C, dim=(-2, -1))
        return cost, pi

    def M(self, C, u, v):
        '''
        "Modified cost for logarithmic updates"
        "$M_{ij} = (-c_{ij} + u_i + v_j) / epsilon$"
        '''
        return (-C + u.unsqueeze(-1) + v.unsqueeze(-2)) / self.eps


# --------------------------------------------------------------------------
# OTA fcos.py: FCOS.get_ground_truth, body of the per-image loop
# --------------------------------------------------------------------------
class OTAAssigner(object):
    """Holds the attributes that FCOS.__init__ sets from the OTA config."""

    def __init__(self, *, num_classes, fpn_strides, focal_loss_alpha,
                 focal_loss_gamma, reg_weight, top_candidates, sinkhorn_eps,
                 sinkhorn_iter, bbox_reg_weights):
        self.num_classes = num_classes
        self.fpn_strides = fpn_strides
        self.focal_loss_alpha = focal_loss_alpha
        self.focal_loss_gamma = focal_loss_gamma
        self.reg_weight = reg_weight
        self.top_candidates = top_candidates
        self.sinkhorn = SinkhornDistance(eps=sinkhorn_eps, max_iter=sinkhorn_iter)
        self.shift2box_transform = Shift2BoxTransform(weights=bbox_reg_weights)

    @torch.no_grad()
    def build_problem(self, shifts_per_image, gt_boxes_tensor, gt_classes,
                      box_cls_per_image, box_delta_per_image):
        # ADAPTED: `shifts_per_image` is the list of per-level (Hi*Wi, 2) shifts,
        # `gt_boxes_tensor` is Boxes.tensor (G, 4) xyxy, `gt_classes` is
        # Instances.gt_classes (G,) int64, box_cls/box_delta are (A, K) / (A, 4).
        shifts_over_all = torch.cat(shifts_per_image, dim=0)

        # In gt box and center.
        deltas = self.shift2box_transform.get_deltas(
            shifts_over_all, gt_boxes_tensor.unsqueeze(1))
        is_in_boxes = deltas.min(dim=-1).values > 0.01

        center_sampling_radius = 2.5
        # ADAPTED: Boxes.get_centers() == (xy1 + xy2) / 2
        centers = (gt_boxes_tensor[:, :2] + gt_boxes_tensor[:, 2:]) / 2
        is_in_centers = []
        for stride, shifts_i in zip(self.fpn_strides, shifts_per_image):
            radius = stride * center_sampling_radius
            center_boxes = torch.cat((
                torch.max(centers - radius, gt_boxes_tensor[:, :2]),
                torch.min(centers + radius, gt_boxes_tensor[:, 2:]),
            ), dim=-1)
            center_deltas = self.shift2box_transform.get_deltas(
                shifts_i, center_boxes.unsqueeze(1))
            is_in_centers.append(center_deltas.min(dim=-1).values > 0)
        is_in_centers = torch.cat(is_in_centers, dim=1)
        del centers, center_boxes, deltas, center_deltas
        is_in_boxes = (is_in_boxes & is_in_centers)

        num_gt = len(gt_classes)
        num_anchor = len(shifts_over_all)
        shape = (num_gt, num_anchor, -1)

        gt_cls_per_image = F.one_hot(
            gt_classes, self.num_classes
        ).float()

        with torch.no_grad():
            loss_cls = sigmoid_focal_loss_jit(
                box_cls_per_image.unsqueeze(0).expand(shape),
                gt_cls_per_image.unsqueeze(1).expand(shape),
                alpha=self.focal_loss_alpha,
                gamma=self.focal_loss_gamma,
            ).sum(dim=-1)

            loss_cls_bg = sigmoid_focal_loss_jit(
                box_cls_per_image,
                torch.zeros_like(box_cls_per_image),
                alpha=self.focal_loss_alpha,
                gamma=self.focal_loss_gamma,
            ).sum(dim=-1)

            gt_delta_per_image = self.shift2box_transform.get_deltas(
                shifts_over_all, gt_boxes_tensor.unsqueeze(1)
            )

            ious, loss_delta = get_ious_and_iou_loss(
                box_delta_per_image.unsqueeze(0).expand(shape),
                gt_delta_per_image,
                box_mode="ltrb",
                loss_type='iou'
            )

            loss = loss_cls + self.reg_weight * loss_delta + 1e6 * (1 - is_in_boxes.float())

            # Performing Dynamic k Estimation
            topk_ious, _ = torch.topk(ious * is_in_boxes.float(), self.top_candidates, dim=1)
            mu = ious.new_ones(num_gt + 1)
            mu[:-1] = torch.clamp(topk_ious.sum(1).int(), min=1).float()
            mu[-1] = num_anchor - mu[:-1].sum()
            nu = ious.new_ones(num_anchor)
            loss = torch.cat([loss, loss_cls_bg.unsqueeze(0)], dim=0)

        # ADAPTED: the loop body is split at the Sinkhorn call so that the same
        # official code can feed a different solver (see assign_one_image).
        return dict(C=loss, mu=mu, nu=nu, ious=ious, is_in_boxes=is_in_boxes,
                    gt_delta=gt_delta_per_image, gt_classes=gt_classes,
                    num_gt=num_gt, num_anchor=num_anchor)

    @torch.no_grad()
    def assign_from_plan(self, problem, pi):
        # ADAPTED: names restored from build_problem's outputs.
        ious, gt_classes = problem["ious"], problem["gt_classes"]
        gt_delta_per_image = problem["gt_delta"]
        num_gt, num_anchor = problem["num_gt"], problem["num_anchor"]
        with torch.no_grad():
            # Rescale pi so that the max pi for each gt equals to 1.
            rescale_factor, _ = pi.max(dim=1)
            pi = pi / rescale_factor.unsqueeze(1)

            max_assigned_units, matched_gt_inds = torch.max(pi, dim=0)
            gt_classes_i = gt_classes.new_ones(num_anchor) * self.num_classes
            fg_mask = matched_gt_inds != num_gt
            gt_classes_i[fg_mask] = gt_classes[matched_gt_inds[fg_mask]]

            box_target_per_image = gt_delta_per_image.new_zeros((num_anchor, 4))
            # ADAPTED: official `torch.arange(num_anchor)[fg_mask]` indexes a CPU
            # tensor with a CUDA mask, which torch>=2 rejects; `.cpu()` on the mask
            # keeps the same values (and the same device->host copy).
            box_target_per_image[fg_mask] = \
                gt_delta_per_image[matched_gt_inds[fg_mask], torch.arange(num_anchor)[fg_mask.cpu()]]

            gt_ious_per_image = ious.new_zeros((num_anchor, 1))
            gt_ious_per_image[fg_mask] = ious[matched_gt_inds[fg_mask],
                                              torch.arange(num_anchor)[fg_mask.cpu()]].unsqueeze(1)

        return dict(gt_classes=gt_classes_i, box_target=box_target_per_image,
                    gt_ious=gt_ious_per_image, assigned_units=max_assigned_units)

    @torch.no_grad()
    def assign_one_image(self, shifts_per_image, gt_boxes_tensor, gt_classes,
                         box_cls_per_image, box_delta_per_image):
        """The official loop body: build the problem, SinkhornDistance, assign."""
        problem = self.build_problem(shifts_per_image, gt_boxes_tensor, gt_classes,
                                     box_cls_per_image, box_delta_per_image)
        # Solving Optimal-Transportation-Plan pi via Sinkhorn-Iteration.
        # ADAPTED: keep (cost, pi) instead of discarding cost.
        sinkhorn_cost, pi = self.sinkhorn(problem["mu"], problem["nu"], problem["C"])
        result = self.assign_from_plan(problem, pi)
        result.update(C=problem["C"], mu=problem["mu"], nu=problem["nu"], cost=sinkhorn_cost,
                      pi=pi, ious=problem["ious"], is_in_boxes=problem["is_in_boxes"])
        return result
