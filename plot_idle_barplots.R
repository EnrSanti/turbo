#!/usr/bin/env Rscript
# Idle-time barplots, MZNC2024, A100 216 blocks, T = 2000 s, only the instances that restarted
# (tables from make_idle_barplot_table.py).
#
# usage: Rscript plot_idle_barplots.R [SUMMARY_CSV] [PER_INSTANCE_CSV] [OUT_DIR]
#    or, in R:  source("plot_idle_barplots.R")   (each plot is shown, then saved)
#   defaults: tables/idle_barplot_ge5s.csv  tables/idle_barplot_ge5s_per_instance.csv  tables/plots
#   (only the restarted instances whose no-restart search is >= 5 s)
#
# Writes PNGs to OUT_DIR:
#   <summary>_pct.png         3 grouped barplots (512 / 4096 / 8192 subproblems), mean of the idle % (unweighted)
#   <summary>_pct_pooled.png  ONE grouped barplot (scenarios side by side, log y), pooled idle % =
#                             sum idle s / sum kernel s (weighted by kernel time)
#   <summary>_sec.png         the same, mean idle seconds per block (log scale)
#   idle_instances_<S>.png    one per scenario S: every instance, idle % of each mode side by side
# idle %  = enr_pct_idle = idle block-time / (216 x kernel time)
# idle s  = idle % / 100 x kernel time = average idle seconds of one block

suppressPackageStartupMessages({ library(ggplot2); library(scales) })

args <- commandArgs(trailingOnly = TRUE)
summ_csv <- if (length(args) >= 1) args[1] else "tables/idle_barplot_ge5s.csv"
inst_csv <- if (length(args) >= 2) args[2] else "tables/idle_barplot_ge5s_per_instance.csv"
out_dir  <- if (length(args) >= 3) args[3] else "tables/plots"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

MODES  <- c("no restart", "restart 10%", "restart 5%", "each block")
COLORS <- setNames(c("#257de0", "#f47230", "#00b894", "#f2a600"), MODES)  # fixed order
scen_lab <- function(s) paste(format(s, big.mark = ","), "subp.")

theme_idle <- theme_minimal(base_size = 11) +
  theme(panel.grid.major.x = element_blank(), panel.grid.minor = element_blank(),
        panel.grid.major.y = element_line(colour = "grey90", linewidth = 0.3),
        legend.position = "top", legend.title = element_blank(),
        strip.text = element_text(face = "bold", size = 11),
        axis.text.x = element_blank(), axis.ticks.x = element_blank())

# show the plot (interactive R / RStudio), then save it as PNG
save <- function(p, name, w, h) {
  if (interactive()) { print(p); readline(paste0(name, ": press <Enter> to save and continue ")) }
  f <- file.path(out_dir, paste0(name, ".png"))
  ggsave(f, p, width = w, height = h, dpi = 200, bg = "white")
  cat("wrote", f, "\n")
}

# ---- 1. summary: 3 grouped barplots ----
d <- read.csv(summ_csv, check.names = FALSE)
d$mode <- factor(d$mode, levels = MODES)
d$scen <- factor(scen_lab(d$subproblems), levels = scen_lab(sort(unique(d$subproblems))))
n_lab  <- aggregate(n ~ scen, d, max)
d$scen_n <- factor(paste0(d$scen, ", instances: ", n_lab$n[match(d$scen, n_lab$scen)]))
d$scen_n <- factor(d$scen_n, levels = unique(d$scen_n[order(d$subproblems)]))
base <- sub("\\.csv$", "", basename(summ_csv))

bars <- function(y, ylab, lab, logy = FALSE) {
  # bars drawn as rectangles from a floor, so on the log scale they all start at the bottom (0.01 s)
  floor_y <- if (logy) 0.01 else 0
  p <- ggplot(d, aes(mode, .data[[y]], fill = mode)) +
    geom_rect(aes(xmin = as.numeric(mode) - 0.4, xmax = as.numeric(mode) + 0.4,
                  ymin = floor_y, ymax = .data[[y]])) +
    geom_text(aes(label = lab(.data[[y]])), vjust = -0.4, size = 3.2, colour = "grey15") +
    facet_wrap(~ scen_n, nrow = 1) +
    scale_fill_manual(values = COLORS) +
    labs(x = NULL, y = ylab) + theme_idle
  if (logy) p + scale_y_log10(labels = label_number(drop0trailing = TRUE), limits = c(floor_y, NA),
                              expand = expansion(mult = c(0, 0.12)))
  else p + scale_y_continuous(expand = expansion(mult = c(0, 0.08)))
}
save(bars("idle_pct_mean", "mean idle (% of block time)",
          function(v) sprintf("%.2f", v)), paste0(base, "_pct"), 9, 4)
# one panel: the 3 scenarios as groups on the x axis, the 4 modes side by side in each group, log y.
# Bars are rectangles from floor_y, so on the log scale they all start at the bottom.
grouped <- function(y, ylab, lab, floor_y = 0.001) {
  bw <- 0.2  # bar width; 4 bars = 0.8 per group
  g <- transform(d, xc = as.numeric(scen_n) + (as.numeric(mode) - 2.5) * bw)
  ggplot(g, aes(fill = mode)) +
    geom_rect(aes(xmin = xc - bw / 2 + 0.01, xmax = xc + bw / 2 - 0.01,
                  ymin = floor_y, ymax = .data[[y]])) +
    geom_text(aes(xc, .data[[y]], label = lab(.data[[y]])), vjust = -0.4, size = 3.1, colour = "grey15") +
    scale_x_continuous(breaks = seq_along(levels(g$scen_n)), labels = levels(g$scen_n),
                       expand = expansion(add = 0.1)) +
    scale_y_log10(breaks = 10^(-3:2), labels = label_number(drop0trailing = TRUE, big.mark = ","),
                  limits = c(floor_y, NA), expand = expansion(mult = c(0, 0.08))) +
    scale_fill_manual(values = COLORS) +
    labs(x = NULL, y = ylab) +
    theme_minimal(base_size = 11) +
    theme(panel.grid.major.x = element_blank(), panel.grid.minor = element_blank(),
          panel.grid.major.y = element_line(colour = "grey90", linewidth = 0.3),
          legend.position = "top", legend.title = element_blank(),
          axis.text.x = element_text(face = "bold", size = 11, colour = "grey15"))
}
save(grouped("idle_pct_pooled", "Time weigheted % of idle time",
             function(v) ifelse(v >= 0.1, sprintf("%.2f", v), sprintf("%.3f", v))),
     paste0(base, "_pct_pooled"), 9, 4.5)
save(bars("idle_s_mean", "mean idle seconds per block (log)",
          function(v) ifelse(v >= 10, sprintf("%.0f", v), sprintf("%.2f", v)), logy = TRUE),
     paste0(base, "_sec"), 9, 4)

# ---- 2. every instance, one plot per scenario ----
r <- read.csv(inst_csv, check.names = FALSE)
r$mode <- factor(r$mode, levels = rev(MODES))  # coord_flip: first mode on top
for (s in sort(unique(r$subproblems))) {
  x <- r[r$subproblems == s, ]
  short <- x$search_norestart_s < 5
  x$inst <- paste0(sub("__", " / ", x$instance), ifelse(short, "  (<5 s)", ""))
  ord <- x[x$mode == "no restart", ]
  x$inst <- factor(x$inst, levels = ord$inst[order(ord$idle_pct)])  # lowest no-restart idle at bottom
  k <- length(unique(x$inst))
  p <- ggplot(x, aes(inst, idle_pct, fill = mode)) +
    geom_col(position = position_dodge(width = 0.85), width = 0.8) +
    coord_flip() +
    scale_fill_manual(values = COLORS, breaks = MODES) +
    scale_y_continuous(limits = c(0, 100), expand = expansion(mult = c(0, 0.02))) +
    labs(x = NULL, y = "idle (% of block time)",
         title = paste0(scen_lab(s), ": every restarted instance (restarted instances = ", k, ")")) +
    theme_minimal(base_size = 10) +
    theme(panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
          legend.position = "top", legend.title = element_blank())
  save(p, paste0("idle_instances_", s), 9, 1.2 + 0.32 * k)
}

