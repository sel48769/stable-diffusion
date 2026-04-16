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
    target_dtype = e_t.dtype
    target_device = e_t.device

    with torch.enable_grad():
        pred_x0_in = pred_x0.detach().to(dtype=target_dtype, device=target_device).requires_grad_(True)

        x_decoded = decode_latent_differentiable(sampler.model, pred_x0_in)
        x_img = torch.clamp((x_decoded + 1.0) / 2.0, min=0.0, max=1.0)

        x_resized = resize_fn(x_img)
        x_norm = (x_resized - mean.to(dtype=x_resized.dtype)) / std.to(dtype=x_resized.dtype)

        logits_ft = model_ft(x_norm)
        logits_un = model_un(x_norm)

        loss_cls = F.cross_entropy(logits_ft, y)
        loss_cls = loss_cls + F.cross_entropy(logits_un, y)
        loss_cons = js_divergence_from_logits(logits_ft, logits_un)
        loss_total = loss_cls + lambda_cons * loss_cons

        grad_pred_x0 = torch.autograd.grad(
            loss_total,
            pred_x0_in,
            retain_graph=False,
            create_graph=False,
            allow_unused=False,
        )[0]

        grad_pred_x0 = grad_pred_x0.to(dtype=target_dtype, device=target_device)

    sigma_t = sampler.ddim_sigmas[index] if not use_original_steps else sampler.ddim_sigmas_for_original_num_steps[index]
    sigma_t = torch.as_tensor(sigma_t, device=target_device, dtype=target_dtype).view(1, 1, 1, 1)

    rho_t = torch.as_tensor(rho, device=target_device, dtype=target_dtype).view(1, 1, 1, 1)

    e_t_guided = e_t + rho_t * sigma_t * grad_pred_x0
    pred_x0_guided = (x - sqrt_one_minus_at.to(dtype=target_dtype) * e_t_guided) / a_t.to(dtype=target_dtype).sqrt()

    return e_t_guided.detach().to(dtype=target_dtype), pred_x0_guided.detach().to(dtype=target_dtype)
