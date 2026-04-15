import torch
import torch.nn.functional as F


def js_divergence_from_logits(logits_p, logits_q):
    p = F.softmax(logits_p, dim=1)
    q = F.softmax(logits_q, dim=1)
    m = 0.5 * (p + q)
    return 0.5 * (
        F.kl_div(F.log_softmax(logits_p, dim=1), m, reduction="batchmean") +
        F.kl_div(F.log_softmax(logits_q, dim=1), m, reduction="batchmean")
    )


def decode_latent_differentiable(model, z):
    """
    Decode latent z to image space without using decode_first_stage(),
    so gradients can flow back to z.
    """
    z = z / model.scale_factor
    x_rec = model.first_stage_model.decode(z)
    return x_rec


def caramel_guidance_fn(
    sampler,
    x,
    c,
    t,
    index,
    e_t,
    pred_x0,
    a_t,
    sqrt_one_minus_at,
    use_original_steps,
    model_ft,
    model_un,
    resize_fn,
    mean,
    std,
    y,
    rho=1.0,
    lambda_cons=1.0,
):
    with torch.enable_grad():
        pred_x0_in = pred_x0.detach().requires_grad_(True)

        # Differentiable latent -> image decode
        x_decoded = decode_latent_differentiable(sampler.model, pred_x0_in)

        # Stable Diffusion decode gives image in [-1, 1]
        x_img = torch.clamp((x_decoded + 1.0) / 2.0, min=0.0, max=1.0)

        # Resize to STL-10 classifier resolution
        x_resized = resize_fn(x_img)

        # Normalize exactly like UIA STL-10 pipeline
        x_norm = (x_resized - mean) / std

        logits_ft = model_ft(x_norm)
        logits_un = model_un(x_norm)

        loss_cls = F.cross_entropy(logits_ft, y) + F.cross_entropy(logits_un, y)
        loss_cons = js_divergence_from_logits(logits_ft, logits_un)
        loss_total = loss_cls + lambda_cons * loss_cons

        grad_pred_x0 = torch.autograd.grad(
            loss_total,
            pred_x0_in,
            retain_graph=False,
            create_graph=False,
            allow_unused=False,
        )[0]

    pred_x0_guided = pred_x0 + rho * grad_pred_x0

    # Recompute guided epsilon from the DDIM relation:
    # pred_x0 = (x - sqrt_one_minus_at * e_t) / sqrt(a_t)
    e_t_guided = (x - a_t.sqrt() * pred_x0_guided) / sqrt_one_minus_at

    return e_t_guided.detach(), pred_x0_guided.detach()
