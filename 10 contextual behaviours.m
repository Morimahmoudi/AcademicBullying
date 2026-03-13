% END-TO-END PIPELINE: Binary Targets (Yes/No), Columns U to AD, N>=100
clear; clc; close all;
%% ===================== USER SETTINGS =====================
filePath = "Updated.xlsx";      
K = 2;                          % 2 Classes (1 = No, 2 = Yes)
minObsToTrain   = 100;          
minSupport      = 100;          % ONLY report patterns with N >= 100
minProbReport   = 0.50;         % ONLY report patterns with Prob_Yes >= 50%

featLettersFixed = ["E","D","C","AI"];  % Age, Ethnicity, Gender, Country
featNameMap = ["Age(E)","Ethnicity(D)","Gender(C)","Country(AI)","AcademicPosition(auto)"];
% CHANGED: Target columns updated to U through AD
targetStartCol = "U";
targetEndCol   = "AD";

outResultsFile  = "results_binary_chain_U_AD.xlsx";
outPredTestFile = "predicted_binary_test.xlsx";
outPredAllFile  = "predicted_binary_all.xlsx";
outFeatDepSingleFile = "feature_dependencies_single_yesno.xlsx";
outFeatDepPairFile   = "feature_dependencies_pairs_yesno.xlsx";
outFeatSetRiskFile   = "feature_set_risk_yesno.xlsx";
figAcc = "fig_binary_accuracy.png";

% ===== Boosted-tree tuning grid =====
boost_method = "RUSBoost";           % Natively handles class imbalance
boost_numCycles_grid = [100 300]; 
boost_learnRate_grid = [0.05 0.1];
boost_maxSplits_grid = [20 50]; 
boost_minLeaf_grid   = [1 5];
%% ===================== 1) READ TABLE =====================
try
    opts = detectImportOptions(filePath, "VariableNamingRule","preserve");
    T = readtable(filePath, opts);
catch
    T = readtable(filePath);
end
% Inline string trimming
varsT = T.Properties.VariableNames;
for idx_col = 1:width(T)
    if iscellstr(T{:,idx_col}) || isstring(T{:,idx_col}) || ischar(T{:,idx_col})
        T.(varsT{idx_col}) = strtrim(string(T{:,idx_col}));
    end
end
N = height(T);
vars = string(T.Properties.VariableNames);
orig = vars;
if isprop(T.Properties, "VariableDescriptions") && ~isempty(T.Properties.VariableDescriptions)
    orig = string(T.Properties.VariableDescriptions);
end
fprintf("Loaded: %s | rows=%d\n", filePath, N);
%% ===================== 2) SELECT FEATURE COLUMNS =====================
featIdxFixed = arrayfun(@(s) excelColToIndex(s), featLettersFixed);
posIdx = pickAcademicPositionColumn(vars, orig);
featIdx = [featIdxFixed(:); posIdx];   
Xtab = T(:, featIdx);
%% ===================== 3) SELECT TARGET BEHAVIORS =====================
yStart = excelColToIndex(targetStartCol);
yEnd   = excelColToIndex(targetEndCol);
yIdx   = yStart:yEnd;
m = numel(yIdx);
Ytab = T(:, yIdx);
behaviorID  = "B" + string(1:m);                  
behaviorHeader = orig(yIdx(:));                   
%% ===================== 4) BUILD FEATURE MATRIX X =====================
ageRaw = Xtab{:,1}; ethRaw = Xtab{:,2}; genRaw = Xtab{:,3}; ctyRaw = Xtab{:,4}; posRaw = Xtab{:,5};
ageCat = categorical(string(ageRaw)); ageCat(ismissing(ageCat)) = categorical("Missing");
ethCat = categorical(string(ethRaw)); ethCat(ismissing(ethCat)) = categorical("Missing");
genCat = categorical(string(genRaw)); genCat(ismissing(genCat)) = categorical("Missing");
ctyCat = categorical(string(ctyRaw)); ctyCat(ismissing(ctyCat)) = categorical("Missing");
posCat = categorical(string(posRaw)); posCat(ismissing(posCat)) = categorical("Missing");
[X_age, ageFeatNames] = oneHotFromCategorical(ageCat, "Age"); 
[X_eth, ethFeatNames] = oneHotFromCategorical(ethCat, "Ethnicity");
[X_gen, genFeatNames] = oneHotFromCategorical(genCat, "Gender");
[X_cty, ctyFeatNames] = oneHotFromCategorical(ctyCat, "Country");
[X_pos, posFeatNames] = oneHotFromCategorical(posCat, "AcademicPos");

X_main = [X_age, X_eth, X_gen, X_cty, X_pos];
featNames = [string(ageFeatNames(:)); string(ethFeatNames(:)); string(genFeatNames(:)); string(ctyFeatNames(:)); string(posFeatNames(:))];
[X, featNames] = dropZeroVarianceCols(double(X_main), featNames);
X = double(X); featNames = string(featNames(:));
p = size(X,2);
%% ===================== 5) ENCODE TARGETS (YES / NO) =====================
Y = nan(N, m);
for j = 1:m
    % CHANGED: Uses encodeYesNo to map 'No'=1, 'Yes'=2
    Y(:,j) = encodeYesNo(Ytab{:,j});
end
%% ===================== 6) TRAIN/TEST SPLIT =====================
rng(42); perm = randperm(N);
nTest = round(0.2*N);
teIdx = perm(1:nTest); trIdx = perm(nTest+1:end);
Xtr = X(trIdx,:); Xte = X(teIdx,:);
Ytr = Y(trIdx,:); Yte = Y(teIdx,:);
ntr = size(Xtr,1); nte = size(Xte,1);
%% ===================== 7) TRAIN INDEPENDENT CLASSIFIERS =====================
pTr = zeros(ntr, K, m); pTe = zeros(nte, K, m);
ModelHat = cell(m,1); BestParams = strings(m,1);

fprintf('\nTraining Independent RUSBoost Models for %d Yes/No Behaviors...\n', m);
for j = 1:m
    obs = ~isnan(Ytr(:,j)); yobs = Ytr(obs,j);
    if sum(obs) < minObsToTrain || length(unique(yobs)) < 2
        pj = empiricalProbs(yobs, K);
        pTr(:,:,j) = repmat(pj, ntr, 1); pTe(:,:,j) = repmat(pj, nte, 1);
        ModelHat{j} = []; BestParams(j) = "EMPIRICAL";
        continue;
    end
    
    Z_tr = Xtr(obs,:); 
    Z_all_tr = Xtr;
    Z_all_te = Xte;
    
    nObs = sum(obs); rng(1000 + j); idxPerm = randperm(nObs);
    nVal = max(1, round(0.2*nObs));
    valLoc = idxPerm(1:nVal); trLoc  = idxPerm(nVal+1:end);
    
    Z_train = Z_tr(trLoc,:); y_train = yobs(trLoc);
    Z_val = Z_tr(valLoc,:); y_val = yobs(valLoc);
    
    bestScore = -inf; bestMdl = []; 
    bestNC = boost_numCycles_grid(1); bestLR = boost_learnRate_grid(1); 
    bestMS = boost_maxSplits_grid(1); bestLeaf = boost_minLeaf_grid(1);
    
    for nc = boost_numCycles_grid
        for lr = boost_learnRate_grid
            for ms = boost_maxSplits_grid
                for leaf = boost_minLeaf_grid
                    tTree = makeTreeTemplate(ms, leaf);
                    try
                        mdl = fitcensemble(Z_train, y_train, 'Method', boost_method, 'Learners', tTree, 'NumLearningCycles', nc, 'LearnRate', lr, 'ClassNames', (1:K));
                        Pva = predict(mdl, Z_val);
                        sc = mean(double(Pva) == y_val);
                        if sc > bestScore
                            bestScore = sc; bestMdl = mdl; bestNC = nc; bestLR = lr; bestMS = ms; bestLeaf = leaf;
                        end
                    catch
                        continue;
                    end
                end
            end
        end
    end
    
    if isempty(bestMdl)
        pj = empiricalProbs(yobs, K);
        pTr(:,:,j) = repmat(pj, ntr, 1); pTe(:,:,j) = repmat(pj, nte, 1);
        continue;
    end
    BestParams(j) = sprintf("RUSBoost|Cycles=%d|LR=%.2f|Splits=%d", bestNC, bestLR, bestMS);
    
    tTreeAll = makeTreeTemplate(bestMS, bestLeaf);
    mdl_all = fitcensemble(Z_tr, yobs, 'Method', boost_method, 'Learners', tTreeAll, 'NumLearningCycles', bestNC, 'LearnRate', bestLR, 'ClassNames', (1:K));
    
    ModelHat{j} = mdl_all;
    [~, Ptr_raw] = predict(mdl_all, Z_all_tr); pTr(:,:,j) = apply_safe_probs(Ptr_raw);
    [~, Pte_raw] = predict(mdl_all, Z_all_te); pTe(:,:,j) = apply_safe_probs(Pte_raw);
end
%% ===================== 8) METRICS & ACCURACY REPORT =====================
Ypred_tr = nan(size(Ytr)); Ypred_te = nan(size(Yte));
for j=1:m, [~, cls] = max(pTr(:,:,j), [], 2); Ypred_tr(:,j) = cls; end
for j=1:m, [~, cls] = max(pTe(:,:,j), [], 2); Ypred_te(:,j) = cls; end

acc_tr = nan(1,m); acc_te = nan(1,m); 

fprintf('\n==================== ACCURACY REPORT (NO VS YES) ====================\n');
fprintf('%-10s | %-15s | %-15s\n', 'Behavior', 'Train Accuracy', 'Test Accuracy');
fprintf('---------------------------------------------------------\n');
for j=1:m
    mask_tr = ~isnan(Ytr(:,j));
    if any(mask_tr), acc_tr(j) = mean(Ypred_tr(mask_tr,j) == Ytr(mask_tr,j)); end
    
    mask_te = ~isnan(Yte(:,j));
    if any(mask_te)
        acc_te(j) = mean(Ypred_te(mask_te,j) == Yte(mask_te,j)); 
    end
    fprintf('%-10s | %-13.2f%% | %-13.2f%%\n', behaviorID(j), acc_tr(j)*100, acc_te(j)*100);
end
fprintf('---------------------------------------------------------\n');
fprintf('%-10s | %-13.2f%% | %-13.2f%%\n', 'OVERALL', mean(acc_tr,'omitnan')*100, mean(acc_te,'omitnan')*100);
fprintf('=====================================================================\n\n');
%% ===================== 9) ALL DATA PREDICTIONS & PATTERNS =====================
pAll = zeros(N, K, m); yAllPred = zeros(N, m);
for j=1:m
    if isempty(ModelHat{j})
        pAll(:,:,j) = ones(N,K)/K;
    else
        [~, Pall_raw] = predict(ModelHat{j}, X);
        pAll(:,:,j) = apply_safe_probs(Pall_raw);
    end
    [~, yAllPred(:,j)] = max(pAll(:,:,j), [], 2);
end

% Class 2 represents "Yes"
probHighAll = squeeze(pAll(:,2,:));  
meanClassAll = yAllPred;                       
globalProbHigh = mean(probHighAll, 1, 'omitnan');  

AgeC = categorical(string(ageRaw)); AgeC(ismissing(AgeC)) = categorical("Missing");
EthC = ethCat; GenC = genCat; CtyC = ctyCat; PosC = posCat;

% SINGLES
singleSpec = {"AgeRange", AgeC; "Ethnicity", EthC; "Gender", GenC; "Country", CtyC; "AcademicPos", PosC};
singleRows = [];
for j=1:m
    for f=1:size(singleSpec,1)
        [G, lev] = findgroups(singleSpec{f,2});
        for k=1:max(G)
            idx = (G==k); nK = sum(idx);
            if nK==0, continue; end
            pHigh = mean(probHighAll(idx,j), 'omitnan');
            if pHigh >= minProbReport
                normRisk = (pHigh - globalProbHigh(j)) * sqrt(nK/(nK+30));
                singleRows = [singleRows; {behaviorID(j), singleSpec{f,1}, string(lev(k)), nK, mean(meanClassAll(idx,j), 'omitnan'), pHigh, normRisk}]; %#ok<AGROW>
            end
        end
    end
end
SingleTbl = cell2table(singleRows, 'VariableNames', {'BehaviorID','Feature','Level','N','MeanPredClass','Prob_Yes','NormalizedRisk'});
SingleTbl = SingleTbl(SingleTbl.Level ~= "Missing" & SingleTbl.N >= minSupport, :);

% PAIRS
pairSpecs = {"Gender×AcademicPos", GenC, PosC; "Ethnicity×Country", EthC, CtyC; "AcademicPos×Country", PosC, CtyC; "AgeRange×Gender", AgeC, GenC; "AgeRange×AcademicPos", AgeC, PosC};
pairRows = [];
for j=1:m
    for s=1:size(pairSpecs,1)
        [G, alev, blev] = findgroups(categorical(string(pairSpecs{s,2})), categorical(string(pairSpecs{s,3})));
        for k=1:max(G)
            idx = (G==k); nK = sum(idx);
            if nK==0, continue; end
            pHigh = mean(probHighAll(idx,j), 'omitnan');
            if pHigh >= minProbReport
                normRisk = (pHigh - globalProbHigh(j)) * sqrt(nK/(nK+30));
                pairRows = [pairRows; {behaviorID(j), pairSpecs{s,1}, string(alev(k)), string(blev(k)), nK, mean(meanClassAll(idx,j), 'omitnan'), pHigh, normRisk}]; %#ok<AGROW>
            end
        end
    end
end
PairTbl = cell2table(pairRows, 'VariableNames', {'BehaviorID','Combo','LevelA','LevelB','N','MeanPredClass','Prob_Yes','NormalizedRisk'});
PairTbl = PairTbl(PairTbl.LevelA ~= "Missing" & PairTbl.LevelB ~= "Missing" & PairTbl.N >= minSupport, :);

% JOINT SETS (3-WAY)
FeatSetTblRows = {};
jointKey = string(AgeC) + "|" + string(GenC) + "|" + string(PosC); 
for j=1:m
    [G, lev] = findgroups(jointKey);
    for k=1:max(G)
        idx = (G==k); nK = sum(idx);
        if nK < minSupport, continue; end
        levk = string(lev(k)); if contains(levk, "Missing"), continue; end
        pHigh = mean(probHighAll(idx,j),'omitnan');
        if pHigh >= minProbReport
            normRisk = (pHigh - globalProbHigh(j)) * sqrt(nK/(nK+30));
            FeatSetTblRows = [FeatSetTblRows; {behaviorID(j), levk, nK, mean(meanClassAll(idx,j),'omitnan'), pHigh, normRisk}]; %#ok<AGROW>
        end
    end
end
if isempty(FeatSetTblRows)
    FeatSetTbl = table(strings(0,1), strings(0,1), zeros(0,1), zeros(0,1), zeros(0,1), zeros(0,1), 'VariableNames', {'BehaviorID','FeatureSet','N','MeanPredClass','Prob_Yes','NormalizedRisk'});
else
    FeatSetTbl = cell2table(FeatSetTblRows, 'VariableNames', {'BehaviorID','FeatureSet','N','MeanPredClass','Prob_Yes','NormalizedRisk'});
end
%% ===================== 10) VERBOSE REPORT (CONSOLE) =====================
fprintf("\n================ YES/NO BEHAVIORS & PATTERNS (PROB >= %.2f) ================\n", minProbReport);
for j=1:m
    Bj = behaviorID(j); bHead = behaviorHeader(j);
    fprintf('%s\n', bHead);
    
    rowsS = SingleTbl(SingleTbl.BehaviorID == Bj, :);
    rowsS = sortrows(rowsS, "Prob_Yes", "descend"); rowsS = rowsS(1:min(5,height(rowsS)), :);
    fprintf('Top single-feature levels (by Prob_Yes):\n');
    for r=1:height(rowsS)
        fprintf('%s = %s | N=%d | Prob_Yes=%.3f | MeanPred=%.2f | NormRisk=%.3f\n', rowsS.Feature(r), rowsS.Level(r), rowsS.N(r), rowsS.Prob_Yes(r), rowsS.MeanPredClass(r), rowsS.NormalizedRisk(r));
    end
    if isempty(rowsS), fprintf('(None meet criteria)\n'); end
    
    rowsP = PairTbl(PairTbl.BehaviorID == Bj, :);
    rowsP = sortrows(rowsP, "Prob_Yes", "descend"); rowsP = rowsP(1:min(5,height(rowsP)), :);
    fprintf('Top pairwise combinations (by Prob_Yes):\n');
    for r=1:height(rowsP)
        fprintf('%s: (%s, %s) | N=%d | Prob_Yes=%.3f | MeanPred=%.2f | NormRisk=%.3f\n', rowsP.Combo(r), rowsP.LevelA(r), rowsP.LevelB(r), rowsP.N(r), rowsP.Prob_Yes(r), rowsP.MeanPredClass(r), rowsP.NormalizedRisk(r));
    end
    if isempty(rowsP), fprintf('(None meet criteria)\n'); end
    
    rowsJ = FeatSetTbl(strcmp(string(FeatSetTbl.BehaviorID), string(Bj)), :);
    rowsJ = sortrows(rowsJ, "Prob_Yes", "descend"); rowsJ = rowsJ(1:min(5,height(rowsJ)), :);
    fprintf('Top joint feature-sets (Age | Gender | Position):\n');
    for r=1:height(rowsJ)
        fprintf('%s | N=%d | Prob_Yes=%.3f | MeanPred=%.2f | NormRisk=%.3f\n', rowsJ.FeatureSet(r), rowsJ.N(r), rowsJ.Prob_Yes(r), rowsJ.MeanPredClass(r), rowsJ.NormalizedRisk(r));
    end
    if isempty(rowsJ), fprintf('(None meet criteria)\n'); end
    
    fprintf('\n');
end

f1 = figure('Position',[60 60 1100 900]); imagesc(cramersV_pairwise(Ytr, K)); axis square; colorbar;
title("Dependence among TRUE behaviors (U to AD)");
set(gca,'XTick',1:m,'XTickLabel',behaviorID,'YTick',1:m,'YTickLabel',behaviorID,'FontSize',9);
safeExportFigure(f1, 'fig_true_dep_U_AD.png', 220);

f2 = figure('Position',[80 80 1100 900]); imagesc(cramersV_pairwise(yAllPred, K)); axis square; colorbar;
title("Dependence among PREDICTED behaviors (U to AD)");
set(gca,'XTick',1:m,'XTickLabel',behaviorID,'YTick',1:m,'YTickLabel',behaviorID,'FontSize',9);
safeExportFigure(f2, 'fig_pred_dep_U_AD.png', 220);

f3 = figure('Position',[100 100 1000 500]);
bar(1:m, [acc_tr(:)*100, acc_te(:)*100], 'grouped');
ylim([0 100]); xticks(1:m); xticklabels(behaviorID);
ylabel('Accuracy (%)'); title('Training vs. Test Accuracy (Yes/No Behaviors)');
legend('Train Accuracy', 'Test Accuracy', 'Location', 'best'); grid on;
safeExportFigure(f3, figAcc, 220);
fprintf("\nDONE.\n");
%% ======================================================================
%% =========================== LOCAL FUNCTIONS ==========================
%% ======================================================================
function idx = excelColToIndex(s)
    s = upper(char(s)); idx = 0;
    for i=1:length(s), idx = idx*26 + (s(i)-'A'+1); end
end
function idx = pickAcademicPositionColumn(vars, orig)
    cands = find(contains(lower(vars), lower("academic position")) | contains(lower(orig), lower("academic position")));
    if isempty(cands), cands = find(contains(lower(vars), lower("targets' positi")) | contains(lower(orig), lower("targets' positi"))); end
    if isempty(cands), cands = find(contains(lower(vars), lower("position")) | contains(lower(orig), lower("position"))); end
    idx = cands(1);
end
function [X, names] = oneHotFromCategorical(C, name)
    cats = categories(C); X = dummyvar(C); names = name + "_" + string(cats);
end
function [X, names] = dropZeroVarianceCols(X, names)
    v = var(X, 0, 1, 'omitnan'); keep = v > 0; X = X(:, keep); names = names(keep);
end
function y = encodeYesNo(raw)
    % Parses Yes/No strings into 1 and 2
    s = lower(strtrim(string(raw))); 
    y = nan(size(s));
    y(s == "no") = 1; 
    y(s == "yes") = 2;
end
function p = empiricalProbs(y, K)
    counts = histcounts(y, 0.5:1:K+0.5); p = counts / sum(counts);
    if sum(counts)==0, p = ones(1,K)/K; end
end

% NEW: Enforces mathematically sound probabilities [0.0, 1.0]
function P_new = apply_safe_probs(P)
    if max(P(:)) > 1 || min(P(:)) < 0
        P_max = max(P, [], 2);
        P_safe = P - P_max;
        P_new = exp(P_safe) ./ sum(exp(P_safe), 2);
    else
        P_new = max(0, min(1, P));
        s = sum(P_new, 2);
        P_new(s>0,:) = P_new(s>0,:) ./ s(s>0);
    end
end

function V = cramersV_pairwise(Y, K)
    m = size(Y,2); V = zeros(m,m);
    for i=1:m
        for j=1:m
            if i==j, V(i,j)=1; continue; end
            mask = ~isnan(Y(:,i)) & ~isnan(Y(:,j)); if sum(mask)==0, continue; end
            C = confusionmat(Y(mask,i), Y(mask,j), 'Order', 1:K); n = sum(C(:)); if n==0, continue; end
            chi2 = 0; rSum = sum(C,2); cSum = sum(C,1);
            for r=1:K, for c=1:K
                e = rSum(r)*cSum(c)/n; if e>0, chi2 = chi2 + (C(r,c)-e)^2/e; end
            end; end
            V(i,j) = sqrt(chi2 / (n * (K-1)));
        end
    end
end
function t = makeTreeTemplate(maxSplits, minLeaf)
    maxSplits = max(0, round(double(maxSplits))); minLeaf = max(1, round(double(minLeaf)));
    try, t = templateTree('MaxNumSplits', maxSplits, 'MinLeafSize', minLeaf); return; catch, end
    try, t = templateTree('MaxSplits', maxSplits, 'MinLeafSize', minLeaf); catch ME
        error("Could not create templateTree. Error: %s", ME.message);
    end
end
function safeExportFigure(figHandle, outFile, dpi)
    if nargin < 3 || isempty(dpi), dpi = 220; end
    try, set(figHandle, 'Renderer','painters'); catch, end
    drawnow;
    try
        exportgraphics(figHandle, outFile, "Resolution", dpi);
    catch
        try
            saveas(figHandle, outFile);
        catch
        end
    end
end