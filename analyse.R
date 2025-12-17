options(repos = c(CRAN = "https://cloud.r-project.org"))

pkgs <- c(
  "readr","dplyr","tidyr","stringr","tibble","lubridate",
  "quanteda","quanteda.textstats",
  "Matrix","glmnet","ggplot2"
)
to_install <- pkgs[!pkgs %in% installed.packages()[, "Package"]]
if(length(to_install) > 0) install.packages(to_install, dependencies = TRUE)

library(tidyr)
library(readr)
library(dplyr)
library(stringr)
library(tibble)
library(lubridate)
library(quanteda)
library(quanteda.textstats)
library(Matrix)
library(glmnet)
library(ggplot2)

set.seed(42)

# 1) Load data
path <- "./otzovik_all_reviews.csv"
df <- read_csv(path, show_col_types = FALSE)

stopifnot(all(c("text","likes","dislikes","date","author") %in% names(df)))

parse_ru_date <- function(x) {
  x <- str_squish(str_to_lower(x))
  x <- str_replace_all(x, "^([0-9]{1,2})\\s+", "\\1 ")
  x <- str_replace_all(x, "\\s+", " ")

  month_map <- c(
    "янв"="01","фев"="02","мар"="03","апр"="04","май"="05","июн"="06",
    "июл"="07","авг"="08","сен"="09","окт"="10","ноя"="11","дек"="12"
  )

  day  <- str_match(x, "^(\\d{1,2})\\s")[,2]
  mon  <- str_match(x, "^\\d{1,2}\\s+([[:alpha:]]{3})\\s")[,2]
  year <- str_match(x, "(\\d{4})$")[,2]

  mon_num <- unname(month_map[mon])
  iso <- ifelse(!is.na(day) & !is.na(mon_num) & !is.na(year),
                sprintf("%04d-%02d-%02d", as.integer(year), as.integer(mon_num), as.integer(day)),
                NA_character_)
  as.Date(iso)
}

df <- df %>%
  mutate(
    date_parsed = parse_ru_date(date),
    likes = as.integer(likes),
    dislikes = as.integer(dislikes)
  )


extract_int_after <- function(x, pattern) {
  m <- str_match(x, pattern)[,2]
  suppressWarnings(as.integer(m))
}

df <- df %>%
  mutate(
    author_clean = str_squish(author),
    author_rep   = extract_int_after(author_clean, "Репутация\\s+(\\d+)"),
    author_all_reviews = extract_int_after(author_clean, "Все\\s+отзывы\\s+автора\\s+(\\d+)"),
    author_country = str_match(author_clean, "Репутация\\s+\\d+\\s+([^,]+)")[,2]
  )


df <- df %>%
  mutate(
    score = likes - dislikes,
    ratio = likes / (likes + dislikes + 1)
  )

q_hi <- quantile(df$score, 0.75, na.rm = TRUE)
q_lo <- quantile(df$score, 0.25, na.rm = TRUE)

df <- df %>%
  mutate(
    useful_proxy = case_when(
      score >= q_hi ~ 1L,
      score <= q_lo ~ 0L,
      TRUE ~ NA_integer_
    )
  )

df2 <- df %>% filter(!is.na(useful_proxy), !is.na(text), nchar(text) > 0)

cat("Total rows:", nrow(df), "\n")
cat("Confident proxy-labeled rows:", nrow(df2), "\n")
cat("Class balance (proxy):\n")
print(table(df2$useful_proxy))

clean_ru <- function(x) {
  x %>%
    str_replace_all("(?i)https?://\\S+", " ") %>%
    str_replace_all("[“”«»]", "\"") %>%
    str_replace_all("…", " ") %>%
    str_replace_all("\\.{2,}", " ") %>%
    str_replace_all("[[:punct:]]+", " ") %>%
    str_replace_all("\\d+", " NUM ") %>%
    str_to_lower() %>%
    str_squish()
}

df2 <- df2 %>% mutate(text_cln = clean_ru(text))

df2_feats <- df2 %>%
  mutate(
    n_chars  = nchar(text),
    n_words  = str_count(text, "\\S+"),
    n_sents  = str_count(text, "[\\.!\\?]+"),
    avg_word = ifelse(n_words > 0, n_chars / n_words, NA_real_),

    n_digits = str_count(text, "\\d"),
    n_money  = str_count(str_to_lower(text), "руб|₽|\\$|€"),
    n_excl   = str_count(text, "!"),
    n_qmark  = str_count(text, "\\?"),
    n_colon  = str_count(text, ":"),
    n_dash   = str_count(text, "—|-"),

    pron_i = str_count(str_to_lower(text), "\\bя\\b|\\bмне\\b|\\bменя\\b|\\bмой\\b"),

    days_from_min = as.numeric(date_parsed - min(date_parsed, na.rm = TRUE))
  ) %>%
  select(
    useful_proxy, score, ratio,
    n_chars, n_words, n_sents, avg_word,
    n_digits, n_money, n_excl, n_qmark, n_colon, n_dash, pron_i,
    author_rep, author_all_reviews, days_from_min
  )

meta_summary <- df2_feats %>%
  group_by(useful_proxy) %>%
  summarise(across(where(is.numeric), ~mean(.x, na.rm = TRUE)), .groups = "drop")
print(meta_summary)

corp <- corpus(df2, text_field = "text_cln")
docvars(corp, "useful_proxy") <- df2$useful_proxy

toks <- tokens(corp, remove_punct = TRUE, remove_symbols = TRUE) %>%
  tokens_remove(stopwords("ru")) %>%
  tokens_remove(c("это","все","всё","очень","просто","такой","который","только","ещё","еще")) %>%
  tokens_select(min_nchar = 2)

toks_ngr <- tokens_ngrams(toks, n = 1:2)

dfm_all <- dfm(toks_ngr)

dfm_all <- dfm(toks_ngr) %>% dfm_trim(min_docfreq = 5)

dfm_tfidf <- quanteda::dfm_tfidf(dfm_all)
dfm_prop <- dfm_weight(dfm_all, scheme = "prop")
key <- textstat_keyness(dfm_prop, target = docvars(dfm_prop, "useful_proxy") == 1)
cat("\nTop key terms for USEFUL (proxy):\n")
print(head(key, 25))
cat("\nTop key terms for NOT useful (proxy):\n")
print(head(key[key$chi2 < 0, ], 25))

X_text <- as(dfm_tfidf, "dgCMatrix")

num_mat <- df2_feats %>%
  select(-useful_proxy, -score, -ratio) %>%
  mutate(across(everything(), ~ifelse(is.na(.x), 0, .x))) %>%
  as.matrix()

X_num <- Matrix(num_mat, sparse = TRUE)

X <- cbind(X_text, X_num)
y <- df2_feats$useful_proxy
n <- nrow(X)
idx <- sample.int(n)
train_idx <- idx[1:floor(0.8*n)]
test_idx  <- idx[(floor(0.8*n)+1):n]

X_train <- X[train_idx, ]
y_train <- y[train_idx]
X_test  <- X[test_idx, ]
y_test  <- y[test_idx]

cvfit <- cv.glmnet(X_train, y_train, family = "binomial", alpha = 1, nfolds = 5)
pred_prob <- as.numeric(predict(cvfit, X_test, s = "lambda.1se", type = "response"))
pred_cls <- ifelse(pred_prob >= 0.5, 1L, 0L)

acc <- mean(pred_cls == y_test)
cat("\nTest accuracy (proxy):", round(acc, 3), "\n")

coefs <- coef(cvfit, s = "lambda.min")

coefs_df <- tibble(feature = rownames(coefs), weight = as.numeric(coefs)) %>%
  filter(feature != "(Intercept)", weight != 0) %>%
  arrange(desc(abs(weight)))

cat("\nNon-zero features (lambda.min):", nrow(coefs_df), "\n")
print(head(coefs_df, 40))

top_pos <- coefs_df %>% filter(weight > 0) %>% arrange(desc(weight)) %>% slice_head(n=30)
top_neg <- coefs_df %>% filter(weight < 0) %>% arrange(weight) %>% slice_head(n=30)

cat("\nTop + (useful):\n"); print(top_pos)
cat("\nTop - (not useful):\n"); print(top_neg)

cat("\nTop + features pushing to USEFUL (proxy):\n")
print(top_pos)

cat("\nTop - features pushing to NOT useful (proxy):\n")
print(top_neg)

topk <- key %>% as.data.frame() %>% slice_max(order_by = abs(chi2), n = 20)

p <- ggplot(topk, aes(x = reorder(feature, chi2), y = chi2)) +
  geom_col() +
  coord_flip() +
  labs(x = NULL, y = "Keyness (chi2 sign)",
       title = "Key terms separating useful vs not useful (proxy labels)")

ggsave("keyness.png", plot = p, width = 10, height = 7, dpi = 150)
ggsave("keyness.pdf", plot = p, width = 10, height = 7)


df2$useful_prob <- as.numeric(
  predict(cvfit, X, s = "lambda.min", type = "response")
)

df2$useful_pred <- ifelse(df2$useful_prob >= 0.5, 1L, 0L)

cat("\nMost useful reviews (by model):\n")
df2 %>%
  select(text, useful_prob, useful_pred) %>%
  arrange(desc(useful_prob)) %>%
  slice_head(n = 3) %>%
  print(width = Inf)

cat("\nLeast useful reviews (by model):\n")
df2 %>%
  select(text, useful_prob, useful_pred) %>%
  arrange(useful_prob) %>%
  slice_head(n = 3) %>%
  print(width = Inf)

write_csv(
  df2 %>% select(text, useful_prob, useful_pred),
  "review_usefulness_predictions.csv"
)