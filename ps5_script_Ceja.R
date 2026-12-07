library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)

# Part 2 - Penalized Regression

# 2.1a
fm <- read_csv("data/fredmd_transformed.csv", show_col_types = FALSE)
dim(fm)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>     # next month's change in the unemployment rate
  filter(!is.na(y_next))

X <- fm_u |> select(-date, -y_next) |> as.matrix()   # predictors: all series this month
y <- fm_u$y_next                                     # target: next month's change

train <- fm_u$date < as.Date("1979-12-01")                                     # 1960-1979
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01") # 1980-1989

X_train <- X[train, ]
y_train <- y[train]
X_val   <- X[val, ]
y_val   <- y[val]

# 2.1b
mean(y_train)
mean(y_val)
# Both means are very close to zero, meaning that there is little average
# month-to-month movement in unemployment. The positive mean in the 
# training sample (0.002531646) shows that the unemployment rate slightly 
# increased during the training period. The validation sample's negative mean 
# (-0.005) shows that the unemployment rate slightly decreased during the during
# the validation period.

# 2.2
grid <- 10^seq(2, -3, length.out = 60)

fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)
# The values λ chosen for each method is 0.01263848 for lasso and 0.28683168
# for ridge. When λ is very large, the coefficients shrink toward zero which 
# causes the model to underfit and omit useful information. When λ is very 
# small, the penalty is nearly zero so the model behaves like OLS and may 
# overfit noise in the training data. It forecasts poorly because the validation
# RMSE is high at both extremes of  λ.

# 2.3
first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))

kept
nrow(kept)
# The lasso keeps 19 of the 121 series. The five series with the largest
# parameters are USTPU (All Employees: Trade, Transportation & Utilities), 
# NDMANEMP (All Employees: Non durable goods), IPMAT (IP: Materials), HOUSTW 
# (Housing Starts, West), and CUSR0000SAS (CPI :Services). The first four are
# negative which makes sense because they are all indicators of economic 
# strength that predict decreases in future unemployment. CUSR0000SAS has a
# positive coefficient, which indicates that increases in the price index is
# correlated with higher future unemployment changes. UNRATE was not kept.

# 2.4a
origins <- which(fm_u$date >= as.Date("1989-12-01"))
own <- X[, "UNRATE"]           # this month's change in unemployment, for the AR(1)

e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))
for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)               # rows in this training sample
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j] <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}

unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
unrate_results
length (origins)
# There are 360 forecasts in the horse race. The lasso model forecasts best
# because it has the lowest RMSE (0.136) and the lowest MAE (0.107). The lasso
# reduces RMSE by ((0.152 - 0.136)/0.152) x 100 = 10.53% relative to the AR(1)
# benchmark.

# 2.4b
forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)
# Since p-value = 0.0001697 < 0.05, we reject the null hypothesis at the 5%
# level.

# 2.4c
plot(fm_u$date[origins], n_kept, type = "l",
      xlab = "Date",
      ylab = "Number of Predictors Kept",
      main = "Lasso Variable Selection Over Time")
# The number of predictors kept by the lasso is not constant, but it seems to
# be stable. This is because the variation is small, meaning that the model
# selects a similar-sized subset of variables.

# 2.5
penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val   <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>            # choose lambda on the validation sample
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}

penalized_race("UNRATE")    # should match your results in 2.4
penalized_race("HOUST")
# For housing starts, the lasso does better because it has a smaller RMSE 
# (0.0761) than ridge (0.102). It suggests that the HOUST is a sparse prediction
# problem. Ridge does worse because it spreads weight across many predictors and
# could introduce noise. It did better in unemployment because it benefits more
# from information contained across a broader set.

# Part 3 - Trees, Forests, and Boosting

# 3.1a
elec <- vic_elec |>
  index_by(Date = as_date(Time)) |>
  summarise(Peak = max(Demand) / 1e3,          # peak half-hourly demand (GW)
            Temp = max(Temperature),           # daily max temperature (C)
            Holiday = any(Holiday)) |>
  mutate(Day = wday(Date, label = TRUE),       # day of the week
         Lag1 = lag(Peak, 1),                  # yesterday's peak
         Lag7 = lag(Peak, 7),                  # peak one week ago
         TempLag1 = lag(Temp, 1)) |>           # yesterday's max temperature
  filter(!is.na(Lag7)) |>
  as_tibble()

# 3.1b
plot(elec$Temp, elec$Peak,
     xlab = "Maximum Temperature (C)",
     ylab = "Peak Demand (GW)",
     main = "Peak Electricity Demand vs. Maximum Temperature")
# The relationship between peak demand and maximum temperate is U-shaped. Demand
# tends to be low at moderate temperatures and higher at both low and high 
# temperatures. This is due to the fact that people use heating during colder
# weather and air cooling during hotter weather.

# 3.2
features <- c("Day", "Holiday", "Temp", "Lag1", "Lag7")

fit_xgb <- function(d, depth, eta, rounds) {
  xgboost(x = d[features], y = d$Peak, nrounds = rounds, max_depth = depth,
          learning_rate = eta, nthreads = 1, seed = 422)
}

tr <- filter(elec, year(Date) == 2012)
va <- filter(elec, year(Date) == 2013)

xgb_grid <- expand_grid(depth = c(2, 4, 6), eta = c(0.05, 0.3), rounds = c(100, 500))
xgb_grid$val_rmse <- NA
for (i in 1:nrow(xgb_grid)) {
  m <- fit_xgb(tr, xgb_grid$depth[i], xgb_grid$eta[i], xgb_grid$rounds[i])
  xgb_grid$val_rmse[i] <- sqrt(mean((va$Peak - predict(m, va[features]))^2))
}
xgb_grid <- arrange(xgb_grid, val_rmse)
xgb_grid
best <- xgb_grid[1, ]
# The code tries 12 combinations of tuning parameters. The combination with a
# tree depth of 2, learning rate of 0.3, 100 rounds, and the lowest validation
# RMSE of 0.315 is chosen. According to the results, shallow trees perform 
# better.

# 3.3
test_dates <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]

elec_fc <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_lin  <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf   <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb  <- fit_xgb(train, best$depth, best$eta, best$rounds)
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw = test$Lag7,
    linear = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest = predict(m_rf, test)$predictions,
    boosting = predict(m_xgb, test[features])))
}

elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)),
              MAE = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}

# 3.3a
elec_accuracy(elec_fc)
# Ranking from best to worst: boosting, quadratic, random forest, linear 
# regression, seasonal naive. The machine-learning models outperform the linear
# and the seasonal-naive models. This means that electricity demand depends on
# non-linear relationships with temperature.

# 3.3b
max(elec$Peak[year(elec$Date) <= 2013])
elec_fc |> filter(Actual > max(elec$Peak[year(elec$Date) <= 2013]))
# The forest and boosting models underpredicted demand on the days when demand
# exceeded the largest peak in the training data; meanwhile, the quadratic 
# regression was closer to the actual peaks This happens because tree-based
# models cannot extrapolate beyond the range of values seen. It would matter to
# a grid operator because underpredicting extreme demand can lead to planning
# insufficient electricity supply. 

# 3.4
features2 <- c(features, "TempLag1")       # add yesterday's temperature

elec_fc2 <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_quad2 <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + TempLag1 + I(TempLag1^2) +
                  Lag1 + Lag7, data = train)
  m_xgb2 <- xgboost(x = train[features2], y = train$Peak, nrounds = best$rounds,
                    max_depth = best$depth, learning_rate = best$eta,
                    nthreads = 1, seed = 422)
  elec_fc2 <- bind_rows(elec_fc2, tibble(
    Date = test$Date, Actual = test$Peak,
    quadratic_templag = predict(m_quad2, test),
    boosting_templag = predict(m_xgb2, test[features2])))
}
elec_accuracy(elec_fc2)
# Adding yesterdays temperatures improves both models. The quadratic model's 
# RMSE falls from 0.337 to 0.272 and boosting falls from 0.318 to 0.300. The 
# new best overall model is now the quadratic one. This tells me that building
# better features can improve forecasts more than choosing a fancier model.

# Part 4 - Forecasting Recessions at Short and Long Horizons

# 4.1
ids <- c("USREC", "GS10", "TB3MS", "UNRATE")
rec_raw <- map(ids, \(id) fredr(series_id = id) |>
                 select(date, value) |>
                 rename(!!id := value)) |>
  reduce(inner_join, by = "date")
write_csv(rec_raw, "data/recession_data.csv")

rec_raw <- read_csv("data/recession_data.csv", show_col_types = FALSE)

# 4.2
rec_race <- function(h) {
  d <- rec_raw |>
    mutate(term = GS10 - TB3MS,                    # term spread
           dunemp = UNRATE - lag(UNRATE, 3),       # 3-month change in unemployment
           rec_h = lead(USREC, h)) |>              # recession h months later
    filter(date >= as.Date("1954-01-01"),
           date <= as.Date("2024-12-01") - months(h))
  first <- which(d$date == as.Date("1979-12-01"))
  out <- NULL
  for (o in first:nrow(d)) {
    train <- d[1:(o - h), ]                        # outcomes known by month o
    m_term <- glm(rec_h ~ term, family = binomial, data = train)
    m_unemp <- glm(rec_h ~ dunemp, family = binomial, data = train)
    m_both <- glm(rec_h ~ term + dunemp, family = binomial, data = train)
    m_rf <- ranger(factor(rec_h) ~ term + dunemp, data = train,
                   probability = TRUE, num.trees = 500)
    out <- bind_rows(out, tibble(
      origin = d$date[o],
      target = d$date[o] + months(h),
      y = d$rec_h[o],
      bench = mean(train$rec_h),
      logit_term = predict(m_term, d[o, ], type = "response"),
      logit_unemp = predict(m_unemp, d[o, ], type = "response"),
      logit_both = predict(m_both, d[o, ], type = "response"),
      forest = predict(m_rf, d[o, ])$predictions[, "1"]))
  }
  out
}

set.seed(422)
rec_fc_3 <- rec_race(3)
set.seed(422)
rec_fc_12 <- rec_race(12)
saveRDS(rec_fc_3, "results/rec_fc_3.rds")
saveRDS(rec_fc_12, "results/rec_fc_12.rds")

# 4.3
score <- function(fc) {
  fc |>
    pivot_longer(bench:forest, names_to = "Model", values_to = "p") |>
    group_by(Model) |>
    summarise(Brier = mean((y - p)^2),
              AUC = as.numeric(auc(y, p, quiet = TRUE)))
}
score(rec_fc_3)
score(rec_fc_12)
# The logit_unemp performs best at the 3 month horizon because it has the lowest
# Brier (0.0819) and the highest AUC (0.884). For the 12 month horizon, the 
# logit_term performs best with a Brier of (0.0843) and an AUC of (0.815). 
# Neither of them beats the benchmark's Brier at both horizons. The best 
# predictor changes with the horizon because in the short run, unemployment
# changes are the strongest predictor. Meanwhile in the long run, the term
# spread is the strongest predictor.

# 4.3b
# The random forest does not always outperform the logit models. It performs
# similarly to the best logit models at the 3 month horizon, and does worse at
# at the 12 month horizon compared to both the term spread and combined logit
# models. A flexible machine learning model may struggle here because recessions
# tend to be rare events in the sample. With limited information, the random
# forest may overfit noise in the training data.

# 4.4a
rec_fc_3 |>
  ggplot(aes(target)) +
  geom_area(aes(y = y), fill = "grey85") +
  geom_line(aes(y = logit_unemp), color = "#D55E00") +
  labs(title = "Probability of Recession in Three Months, 
       Logit with Unemployment Change",
       x = "Month being forecast", y = "Probability") +
  theme_minimal()
# The forecast does not give a warning before each recession begins, it mostly
# rises sharply around the start of the recession or after. For a policymaker
# who wants to use this forecast, the usefulness to prevent recessions is
# limited. It is useful to identify recessions in the near term, but it does
# not provide enough time to implement policies.

# 4.4b
roc_3 <- roc(rec_fc_3$y, rec_fc_3$logit_unemp, quiet = TRUE)
plot(roc_3, legacy.axes = TRUE)

rec_fc_3 |>
  mutate(bin = cut(logit_unemp, c(0, 0.1, 0.2, 0.4, 1))) |>
  group_by(bin) |>
  summarise(months = n(),
            avg_forecast = mean(logit_unemp),
            share_recession = mean(y))
# The ROC curve looks to have a strong predictive performance. Although, the
# calibration seems to be mixed because it overpredicts recession risk in the
# lowest and highest probability bin; meanwhile, in underpredicts risk in the
# 0.2-0.4 bin.

# 4.4c
rec_fc_3 |>
  summarise(TPR = mean(logit_unemp[y == 1] > 0.25),
            FPR = mean(logit_unemp[y == 0] > 0.25))
# A true positive rate of 0.491 means that the rule correctly signals about
# 49.1% of recessions. A false positive rate of 0.0582 means that the
# manufacturer would incorrectly cut back production in 5.82% of non-recession
# periods. A missed recession is much more costly than a false alarm, the
# manufacturer should lower the 25% threshold. It would increase the TPR and
# provide more warnings before recessions. However, it would also increase the
# FPR and lead to more production cuts. 

