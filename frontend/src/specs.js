const D='data_analysis/',L='leakage/',M='models/',DR='dimensionality_reduction/'
// Each tab: [id, label, one-line idea, items]. Item: c = bar | hbar | line | tbl | fig | ver. Edit freely: only charts that explain an idea.
export const EDA=[
['q','Data quality','What is in the file, what is wrong with it, and what we removed before modelling.',[
 {c:'tbl',f:D+'dataset_overview.csv',title:'Dataset at a glance'},
 {c:'hbar',f:D+'missing_values.csv',y:['missing_pct'],title:'Missing values (%)',note:'Agent and Company are NULL when no agency or company was involved. That is a real state, not noise.'},
 {c:'bar',f:D+'row_filtering.csv',x:'step',y:['rows_remaining'],w:1,title:'Rows kept after each cleaning rule',note:'Exact duplicates are the biggest cut, which is why they are flagged and removed before any split.'},
 {c:'bar',f:D+'duplicates_summary.csv',x:'IsCanceled',y:['duplicate_share'],title:'Duplicate share by outcome (0 = kept, 1 = cancelled)',note:'Cancelled bookings are duplicated far more often, so keeping duplicates would inflate the cancellation rate.'},
 {c:'fig',f:D+'fig12_duplicates_profile.png',title:'Who the duplicates are'}]],
['d','Distributions','Which variables are skewed or have outliers, and why some models need a log transform.',[
 {c:'bar',f:D+'skew_outliers.csv',y:['skew_raw','skew_after_log1p'],title:'Skewness before and after log1p',note:'Near 0 is symmetric. Linear and distance models need this; trees do not.'},
 {c:'bar',f:D+'skew_outliers.csv',y:['pct_outside_1.5IQR'],title:'Share of outliers (outside 1.5 × IQR, %)'},
 {c:'fig',f:D+'fig02_numeric_distributions.png',w:1,title:'Numeric distributions'},
 {c:'fig',f:D+'fig05_categorical_distributions.png',title:'Categorical distributions'},
 {c:'fig',f:D+'fig17_adr_outliers_by_segment.png',title:'ADR outliers by market segment'}]],
['t','Targets','What is related to cancellation and to price.',[
 {c:'hbar',f:D+'cramers_v_with_target.csv',y:['cramers_v_with_IsCanceled'],sort:1,top:12,title:"Association with IsCanceled (Cramér's V)"},
 {c:'hbar',f:D+'mutual_information.csv',y:['MI_IsCanceled'],sort:1,top:12,title:'Mutual information with IsCanceled'},
 {c:'hbar',f:D+'mutual_information.csv',y:['MI_ADR'],sort:1,top:12,title:'Mutual information with ADR'},
 {c:'fig',f:D+'fig06_cancellation_by_category.png',w:1,title:'Cancellation rate by category'},
 {c:'fig',f:D+'fig07_adr_analysis.png',w:1,title:'ADR by season, segment and room'}]],
['time','Time & drift','Prices and cancellations change over time, so the split is chronological.',[
 {c:'line',f:D+'monthly_trend.csv',x:'ArrivalDate',y:['cancel_rate'],title:'Cancellation rate by arrival month'},
 {c:'line',f:D+'monthly_trend.csv',x:'ArrivalDate',y:['mean_ADR'],title:'Mean ADR by arrival month'},
 {c:'bar',f:D+'split_summary.csv',y:['rows'],title:'Rows in train / validation / test',note:'The test set stays locked until the final evaluation.'},
 {c:'hbar',f:D+'drift_train_vs_val.csv',x:'feature',y:['psi_seasonal'],sort:1,top:10,title:'Drift, train vs validation (PSI)',note:'PSI above 0.25 means a major shift in that variable.'},
 {c:'fig',f:D+'fig09_time_split.png',w:1,title:'The chronological split'}]],
['p','Preprocessing','How each model family receives the data.',[
 {c:'tbl',f:D+'preprocessing_by_model_family.csv',cols:['model_family','models','numeric_treatment','categorical_treatment'],w:1,title:'Treatment by model family'},
 {c:'fig',f:D+'fig03_skew_log_transform.png',title:'Effect of the log transform'},{c:'fig',f:D+'fig16_pca_preview.png',title:'PCA preview'}]]]
export const LEAK=[
['cost','What leaking would cost','Adding a leaky column back makes the scores look better. That is the trap.',[
 {c:'hbar',f:L+'classification/audit_leak_cost_classification.csv',y:['gain_vs_reference_AUC'],sort:1,title:'Classification: AUC gained by adding a column back',note:'Big jumps are the signature of leakage.'},
 {c:'hbar',f:L+'regression/audit_leak_cost_regression.csv',y:['gain_vs_reference_R2'],sort:1,title:'Regression: R² gained by adding a column back'},
 {c:'bar',f:L+'classification/audit_variants_classification.csv',x:'variant',y:['AUC'],title:'Classification AUC by feature set',note:'Near-identical scores mean the chosen set loses nothing.'},
 {c:'bar',f:L+'regression/audit_variants_regression.csv',x:'variant',y:['R2'],title:'Regression R² by feature set'}]],
['more','Hidden traps and clustering','Columns that look innocent, and a check that clusters never depend on an outcome.',[
 {c:'bar',f:L+'shared/previous_cancellations_contamination_by_year.csv',x:'ArrivalDateYear',y:['cancel_rate'],title:'Rows with prior cancellations but not flagged as repeat guests',note:'Almost all of them are cancelled, so the raw counter is contaminated by the outcome.'},
 {c:'bar',f:L+'clustering/investigation_cluster_sensitivity.csv',x:'run',y:['silhouette','adjusted_rand_vs_reference'],title:'Does adding one column change the clusters?',note:'A low adjusted Rand index means the clusters changed a lot.'},
 {c:'fig',f:L+'shared/investigation_proxy_stability.png',title:'Are the proxies stable over time?'},
 {c:'fig',f:L+'clustering/evidence_cluster_no_target.png',title:'Clusters without the target'}]]]
export const CLU=[
['cmp','Algorithms','Baseline settings of each algorithm, judged with unsupervised scores only.',[
 {c:'bar',f:M+'clustering/baseline_clustering_results.csv',x:'algorithm',y:['silhouette'],title:'Silhouette (higher is better)'},
 {c:'bar',f:M+'clustering/baseline_clustering_results.csv',x:'algorithm',y:['davies_bouldin'],title:'Davies–Bouldin (lower is better)'}]],
['k','Choosing k','The number of clusters is chosen from the data, not by hand.',[
 {c:'line',f:M+'clustering/kmeans_k_sweep.csv',x:'k',y:['silhouette'],title:'Silhouette by k'},
 {c:'line',f:M+'clustering/kmeans_k_sweep.csv',x:'k',y:['inertia'],title:'Inertia by k (elbow)'},
 {c:'line',f:M+'clustering/kmeans_k_sweep.csv',x:'k',y:['davies_bouldin'],title:'Davies–Bouldin by k'}]],
['seg','Segments','What the discovered groups look like.',[
 {c:'tbl',f:M+'clustering/kmeans_baseline_cluster_profile.csv',cols:['cluster','share_%','mean_LeadTime','mean_TotalNights','mean_ADR','top_MarketSegment','posthoc_cancel_rate'],w:1,title:'K-Means segments',note:'The cancellation rate is only for interpretation. It was never used to build the clusters.'},
 {c:'fig',f:M+'clustering/cluster_pca_baseline.png',title:'K-Means in 2D (PCA)'},{c:'fig',f:M+'clustering/gmm_clusters_pca.png',title:'GMM in 2D (PCA)'}]],
['tune','Tuning','Best parameter settings found for GMM and BIRCH.',[
 {c:'tbl',f:M+'clustering/gmm_tuning_results.csv',cols:['n_components','covariance_type','silhouette','davies_bouldin','selected'],sort:'silhouette',title:'GMM: best settings'},
 {c:'tbl',f:M+'clustering/birch_tuning_results.csv',cols:['threshold','branching_factor','n_clusters','silhouette','davies_bouldin'],sort:'silhouette',title:'BIRCH: best settings'},
 {c:'fig',f:M+'clustering/birch_cluster_sizes.png',title:'BIRCH cluster sizes'},{c:'fig',f:M+'clustering/cluster_k_selection.png',title:'k selection'}]]]
export const DIM=[
['study','Four-way study','Baseline, tune → reduce, reduce → tune and tune → reduce → tune, compared for each model.',[]],
['pca','PCA','How many components keep the information?',[
 {c:'line',f:DR+'pca_variance_classification.csv',y:['cumulative'],title:'Cumulative explained variance',note:'The number kept is chosen where the curve flattens.'},
 {c:'tbl',f:DR+'pca_top_loadings_classification.csv',max:10,w:1,title:'What each component is made of'}]],
['cmp','With vs without','Does compressing the features help the classifier?',[
 {c:'bar',f:DR+'dimred_comparison_classification.csv',lab:['model','variant','n_components'],y:['val_ROC_AUC'],w:1,h:300,title:'Validation ROC-AUC: original vs PCA vs LDA'},
 {c:'tbl',f:DR+'lda_summary_classification.csv',title:'LDA axis'}]]]
export const ARENA=[
['cls','Classification','Every baseline model on the same split.',[
 {c:'bar',f:M+'classification/baseline_classification_results.csv',x:'model',y:['cv_ROC_AUC_mean','val_ROC_AUC'],title:'ROC-AUC: cross-validation vs validation'},
 {c:'bar',f:M+'classification/baseline_classification_results.csv',x:'model',y:['val_Precision','val_Recall','val_F1'],title:'Precision, recall and F1'},
 {c:'bar',f:M+'classification/baseline_classification_results.csv',x:'model',y:['fit_time_s'],title:'Fit time (s)'}]],
['reg','Regression','Every baseline model on the same split, then the tuned comparison.',[
 {c:'bar',f:M+'regression/baseline_regression_results.csv',x:'model',y:['cv_R2_mean','val_R2'],title:'R²: cross-validation vs validation'},
 {c:'bar',f:M+'regression/baseline_regression_results.csv',x:'model',y:['val_MAE'],title:'Validation MAE (lower is better)'},
 {c:'bar',f:M+'regression/baseline_regression_mae_comparison.csv',x:'model',y:['val_MAE'],title:'Tuned vs benchmark: validation MAE'},
 {c:'tbl',f:M+'regression/baseline_regression_mae_comparison.csv',cols:['model','kind','val_MAE','val_R2','fit_time_s'],w:1,title:'Tuned vs benchmark models'}]],
['sea','Seasonality','Does the model hold up in every month of the validation period?',[
 {c:'tbl',f:'seasonal_analysis/validation_by_month_classification.csv',cols:['period','model','bookings','cancel_rate','AUC','Brier_skill_vs_baseline'],max:24,w:1,title:'Classification by month'},
 {c:'fig',f:'seasonal_analysis/fig19_validation_by_month.png',w:1,title:'Validation scores by month'}]]]
