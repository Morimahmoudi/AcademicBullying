
% ARCHITECTURE: Two-Stage Stacked Multi-Class Random Forest
% GOAL: Retain 5 classes, use behaviors as features for other behaviors.
% EXTRACTION: Exhaustively isolates and reports 1, 2, 3, 4, and 5-way 
% joint demographics that predict Level 4 or 5 (Often/Always) combined.
clear; clc; close all;

%% ===================== USER SETTINGS =====================
filePath = "Updated.xlsx";      
K = 5;                          % 5 Distinct Classes (1=Never to 5=Always)
addInteractions = true;         
minObsToTrain   = 100;          
ageNumBins = 5;                 

% Pattern filtering for Level 4/5 extraction
minSupport = 100;               % Minimum N required to report a pattern
minProbReport = 0.50;           % Show groups where P(4) + P(5) >= 50%

% Excel feature mapping
featLettersFixed = ["E","D","C","AI"];  
targetStartCol = "F"; targetEndCol = "T";

% RF Tuning
boost_numCycles_grid = [100];
boost_maxSplits_grid = [20]; 
boost_minLeaf_grid   = [2];
boost_method = "Bag";           

%% ===================== 1-4) DATA PREP =====================
try, opts = detectImportOptions(filePath, "VariableNamingRule","preserve"); T = readtable(filePath, opts); catch, T = readtable(filePath); end
varsT = T.Properties.VariableNames;
for idx_col = 1:width(T)
    if iscellstr(T{:,idx_col}) || isstring(T{:,idx_col}) || ischar(T{:,idx_col})
        T.(varsT{idx_col}) = strtrim(string(T{:,idx_col}));
    end
end
N = height(T); vars = string(T.Properties.VariableNames); orig = vars;
if isprop(T.Properties, "VariableDescriptions") && ~isempty(T.Properties.VariableDescriptions), orig = string(T.Properties.VariableDescriptions); end

featIdxFixed = arrayfun(@(s) excelColToIndex(s), featLettersFixed);
posIdx = pickAcademicPositionColumn(vars, orig);
featIdx = [featIdxFixed(:); posIdx]; Xtab = T(:, featIdx);

yIdx = excelColToIndex(targetStartCol):excelColToIndex(targetEndCol);
m = numel(yIdx); Ytab = T(:, yIdx);
behaviorID = "B" + string(1:m); behaviorHeader = orig(yIdx(:));                   

ageRaw = Xtab{:,1}; ethRaw = Xtab{:,2}; genRaw = Xtab{:,3}; ctyRaw = Xtab{:,4}; posRaw = Xtab{:,5};
ageNum = parseNumeric(ageRaw); useAgeNumeric = (sum(~isnan(ageNum)) > 0.8*N);
if useAgeNumeric, [ageBinCat, ~] = makeAgeBins(ageNum, ageNumBins); [X_age, ageFeatNames] = oneHotFromCategorical(ageBinCat, "AgeRange");
else, ageCat = categorical(string(ageRaw)); ageCat(ismissing(ageCat)) = categorical("Missing"); [X_age, ageFeatNames] = oneHotFromCategorical(ageCat, "Age"); ageBinCat = ageCat; end
ethCat = categorical(string(ethRaw)); ethCat(ismissing(ethCat)) = categorical("Missing");
genCat = categorical(string(genRaw)); genCat(ismissing(genCat)) = categorical("Missing");
ctyCat = categorical(string(ctyRaw)); ctyCat(ismissing(ctyCat)) = categorical("Missing");
posCat = categorical(string(posRaw)); posCat(ismissing(posCat)) = categorical("Missing");

[X_eth, ethFeatNames] = oneHotFromCategorical(ethCat, "Ethnicity"); [X_gen, genFeatNames] = oneHotFromCategorical(genCat, "Gender");
[X_cty, ctyFeatNames] = oneHotFromCategorical(ctyCat, "Country"); [X_pos, posFeatNames] = oneHotFromCategorical(posCat, "AcademicPos");
X_main = [X_age, X_eth, X_gen, X_cty, X_pos]; featNames_main = [string(ageFeatNames(:)); string(ethFeatNames(:)); string(genFeatNames(:)); string(ctyFeatNames(:)); string(posFeatNames(:))];

if addInteractions
    [X_int, featNames_int] = buildSelectedInteractions(X_age, false, X_gen, X_pos, X_eth, X_cty, string(ageFeatNames), genFeatNames, posFeatNames, ethFeatNames, ctyFeatNames);
    X_demo = [X_main, X_int]; featNames = [featNames_main(:); featNames_int(:)];
else, X_demo = X_main; featNames = featNames_main(:); end
[X_demo, featNames] = dropZeroVarianceCols(double(X_demo), featNames); X_demo = double(X_demo); 

Y = nan(N, m); for j = 1:m, Y(:,j) = encodeLikert5(Ytab{:,j}); end
rng(42); perm = randperm(N); nTest = round(0.2*N); teIdx = perm(1:nTest); trIdx = perm(nTest+1:end);

%% ===================== 5) STAGE 1: INDEPENDENT BASE MODELS =====================
pTr_s1 = zeros(length(trIdx), K, m); pTe_s1 = zeros(length(teIdx), K, m); pAll_s1 = zeros(N, K, m);
fprintf('\n--- STAGE 1: Extracting 5-Class Probabilities for Correlation ---\n');

for j = 1:m
    y_tr = Y(trIdx, j); obs_tr = ~isnan(y_tr);
    if sum(obs_tr) < minObsToTrain, continue; end
    
    tTree = makeTreeTemplate(boost_maxSplits_grid(1), boost_minLeaf_grid(1));
    mdl_s1 = fitcensemble(X_demo(trIdx(obs_tr),:), y_tr(obs_tr), 'Method', boost_method, ...
        'Learners', tTree, 'NumLearningCycles', boost_numCycles_grid(1), 'ClassNames', 1:K);
    
    [~, oob_probs] = oobPredict(mdl_s1);
    temp_tr = ones(length(trIdx), K) / K; temp_tr(obs_tr, :) = oob_probs;
    pTr_s1(:,:,j) = temp_tr;
    
    [~, pTe_s1(:,:,j)]  = predict(mdl_s1, X_demo(teIdx, :));
    [~, pAll_s1(:,:,j)] = predict(mdl_s1, X_demo);
end

%% ===================== 6) STAGE 2: STACKED INTERCONNECTED MODELS =====================
pTr_s2 = zeros(length(trIdx), K, m); pTe_s2 = zeros(length(teIdx), K, m); pAll_s2 = zeros(N, K, m);
fprintf('--- STAGE 2: Training Final Models using Cross-Behavior Features ---\n');

for j = 1:m
    other_idx = setdiff(1:m, j); 
    
    X_s2_tr  = [X_demo(trIdx, :), reshape(pTr_s1(:,:,other_idx), length(trIdx), K*14)];
    X_s2_te  = [X_demo(teIdx, :), reshape(pTe_s1(:,:,other_idx), length(teIdx), K*14)];
    X_s2_all = [X_demo,           reshape(pAll_s1(:,:,other_idx), N, K*14)];
    
    y_tr = Y(trIdx, j); obs_tr = ~isnan(y_tr);
    if sum(obs_tr) < minObsToTrain, continue; end
    
    tTree = makeTreeTemplate(boost_maxSplits_grid(1), boost_minLeaf_grid(1));
    mdl_s2 = fitcensemble(X_s2_tr(obs_tr,:), y_tr(obs_tr), 'Method', boost_method, ...
        'Learners', tTree, 'NumLearningCycles', boost_numCycles_grid(1), 'ClassNames', 1:K);
    
    [~, pTr_s2(obs_tr,:,j)] = predict(mdl_s2, X_s2_tr(obs_tr,:));
    [~, pTe_s2(:,:,j)]      = predict(mdl_s2, X_s2_te);
    [~, pAll_s2(:,:,j)]     = predict(mdl_s2, X_s2_all);
end

%% ===================== 7) METRICS REPORT =====================
acc_tr_strict = nan(1,m); acc_tr_pm1 = nan(1,m);
acc_te_strict = nan(1,m); acc_te_pm1 = nan(1,m);

fprintf('\n==================== ACCURACY REPORT (5-CLASS STACKED) ====================\n');
fprintf('%-6s | %-12s | %-12s || %-12s | %-12s\n', 'Behav', 'Train Strict', 'Train +/-1', 'Test Strict', 'Test +/-1');
fprintf('-----------------------------------------------------------------------\n');

for j=1:m
    valid_tr = ~isnan(Y(trIdx,j)); [~, cls_tr] = max(pTr_s2(valid_tr,:,j), [], 2);
    if any(valid_tr)
        yt_tr = Y(trIdx(valid_tr), j); 
        acc_tr_strict(j) = mean(cls_tr == yt_tr); 
        acc_tr_pm1(j)    = mean(abs(cls_tr - yt_tr) <= 1); 
    end
    
    valid_te = ~isnan(Y(teIdx,j)); [~, cls_te] = max(pTe_s2(valid_te,:,j), [], 2);
    if any(valid_te)
        yt_te = Y(teIdx(valid_te), j); 
        acc_te_strict(j) = mean(cls_te == yt_te); 
        acc_te_pm1(j)    = mean(abs(cls_te - yt_te) <= 1); 
    end
    
    fprintf('%-6s | %-11.1f%% | %-11.1f%% || %-11.1f%% | %-11.1f%%\n', ...
        behaviorID(j), acc_tr_strict(j)*100, acc_tr_pm1(j)*100, acc_te_strict(j)*100, acc_te_pm1(j)*100);
end

%% ===================== 8) EXHAUSTIVE PATTERN EXTRACTION (1 TO 5-WAY) =====================
if useAgeNumeric, AgeC = ageBinCat; else, AgeC = categorical(string(ageRaw)); AgeC(ismissing(AgeC)) = categorical("Missing"); end
EthC = ethCat; GenC = genCat; CtyC = ctyCat; PosC = posCat;

singleRows = cell(0, 6); 
pairRows = cell(0, 7);
tripleRows = cell(0, 8);
quadRows = cell(0, 9);
quintRows = cell(0, 10);

for j=1:m
    % --- 1-Way (Single) ---
    singleSpec = {"AgeRange", AgeC; "Ethnicity", EthC; "Gender", GenC; "Country", CtyC; "AcademicPos", PosC};
    for f=1:size(singleSpec,1)
        [G, lev] = findgroups(singleSpec{f,2});
        for k=1:max(G)
            idx = (G==k); nK = sum(idx); if nK < minSupport, continue; end
            p_high = mean(pAll_s2(idx, 4, j) + pAll_s2(idx, 5, j), 'omitnan');
            if p_high >= minProbReport, singleRows = [singleRows; {behaviorID(j), singleSpec{f,1}, string(lev(k)), nK, "Level 4 or 5", p_high}]; end %#ok<AGROW>
        end
    end
    
    % --- 2-Way (Pairs - All 10 Combinations) ---
    pairSpecs = {
        "AgeRange×Ethnicity", AgeC, EthC; "AgeRange×Gender", AgeC, GenC; "AgeRange×Country", AgeC, CtyC; "AgeRange×AcademicPos", AgeC, PosC;
        "Ethnicity×Gender", EthC, GenC; "Ethnicity×Country", EthC, CtyC; "Ethnicity×AcademicPos", EthC, PosC;
        "Gender×Country", GenC, CtyC; "Gender×AcademicPos", GenC, PosC; "Country×AcademicPos", CtyC, PosC
    };
    for s=1:size(pairSpecs,1)
        [G, alev, blev] = findgroups(categorical(string(pairSpecs{s,2})), categorical(string(pairSpecs{s,3})));
        for k=1:max(G)
            idx = (G==k); nK = sum(idx); if nK < minSupport, continue; end
            p_high = mean(pAll_s2(idx, 4, j) + pAll_s2(idx, 5, j), 'omitnan');
            if p_high >= minProbReport, pairRows = [pairRows; {behaviorID(j), pairSpecs{s,1}, string(alev(k)), string(blev(k)), nK, "Level 4 or 5", p_high}]; end %#ok<AGROW>
        end
    end

    % --- 3-Way (Triplets - All 10 Combinations) ---
    tripleSpecs = {
        "AgeRange×Ethnicity×Gender", AgeC, EthC, GenC; "AgeRange×Ethnicity×Country", AgeC, EthC, CtyC; "AgeRange×Ethnicity×AcademicPos", AgeC, EthC, PosC;
        "AgeRange×Gender×Country", AgeC, GenC, CtyC; "AgeRange×Gender×AcademicPos", AgeC, GenC, PosC; "AgeRange×Country×AcademicPos", AgeC, CtyC, PosC;
        "Ethnicity×Gender×Country", EthC, GenC, CtyC; "Ethnicity×Gender×AcademicPos", EthC, GenC, PosC; "Ethnicity×Country×AcademicPos", EthC, CtyC, PosC;
        "Gender×Country×AcademicPos", GenC, CtyC, PosC
    };
    for s=1:size(tripleSpecs,1)
        [G, alev, blev, clev] = findgroups(categorical(string(tripleSpecs{s,2})), categorical(string(tripleSpecs{s,3})), categorical(string(tripleSpecs{s,4})));
        for k=1:max(G)
            idx = (G==k); nK = sum(idx); if nK < minSupport, continue; end
            p_high = mean(pAll_s2(idx, 4, j) + pAll_s2(idx, 5, j), 'omitnan');
            if p_high >= minProbReport, tripleRows = [tripleRows; {behaviorID(j), tripleSpecs{s,1}, string(alev(k)), string(blev(k)), string(clev(k)), nK, "Level 4 or 5", p_high}]; end %#ok<AGROW>
        end
    end

    % --- 4-Way (Quads - All 5 Combinations) ---
    quadSpecs = {
        "AgeRange×Ethnicity×Gender×Country", AgeC, EthC, GenC, CtyC;
        "AgeRange×Ethnicity×Gender×AcademicPos", AgeC, EthC, GenC, PosC;
        "AgeRange×Ethnicity×Country×AcademicPos", AgeC, EthC, CtyC, PosC;
        "AgeRange×Gender×Country×AcademicPos", AgeC, GenC, CtyC, PosC;
        "Ethnicity×Gender×Country×AcademicPos", EthC, GenC, CtyC, PosC
    };
    for s=1:size(quadSpecs,1)
        [G, alev, blev, clev, dlev] = findgroups(categorical(string(quadSpecs{s,2})), categorical(string(quadSpecs{s,3})), categorical(string(quadSpecs{s,4})), categorical(string(quadSpecs{s,5})));
        for k=1:max(G)
            idx = (G==k); nK = sum(idx); if nK < minSupport, continue; end
            p_high = mean(pAll_s2(idx, 4, j) + pAll_s2(idx, 5, j), 'omitnan');
            if p_high >= minProbReport, quadRows = [quadRows; {behaviorID(j), quadSpecs{s,1}, string(alev(k)), string(blev(k)), string(clev(k)), string(dlev(k)), nK, "Level 4 or 5", p_high}]; end %#ok<AGROW>
        end
    end

    % --- 5-Way (Quint - The 1 Combination) ---
    quintSpecs = {"AgeRange×Ethnicity×Gender×Country×AcademicPos", AgeC, EthC, GenC, CtyC, PosC};
    for s=1:size(quintSpecs,1)
        [G, alev, blev, clev, dlev, elev] = findgroups(categorical(string(quintSpecs{s,2})), categorical(string(quintSpecs{s,3})), categorical(string(quintSpecs{s,4})), categorical(string(quintSpecs{s,5})), categorical(string(quintSpecs{s,6})));
        for k=1:max(G)
            idx = (G==k); nK = sum(idx); if nK < minSupport, continue; end
            p_high = mean(pAll_s2(idx, 4, j) + pAll_s2(idx, 5, j), 'omitnan');
            if p_high >= minProbReport, quintRows = [quintRows; {behaviorID(j), quintSpecs{s,1}, string(alev(k)), string(blev(k)), string(clev(k)), string(dlev(k)), string(elev(k)), nK, "Level 4 or 5", p_high}]; end %#ok<AGROW>
        end
    end
end

% Create Tables
if isempty(singleRows), SingleTbl = cell2table(cell(0,6), 'VariableNames', {'BehaviorID','Feature','Level','N','PredictedBehavior','Probability'}); else, SingleTbl = cell2table(singleRows, 'VariableNames', {'BehaviorID','Feature','Level','N','PredictedBehavior','Probability'}); SingleTbl = SingleTbl(SingleTbl.Level ~= "Missing", :); end
if isempty(pairRows), PairTbl = cell2table(cell(0,7), 'VariableNames', {'BehaviorID','Combo','LevelA','LevelB','N','PredictedBehavior','Probability'}); else, PairTbl = cell2table(pairRows, 'VariableNames', {'BehaviorID','Combo','LevelA','LevelB','N','PredictedBehavior','Probability'}); PairTbl = PairTbl(PairTbl.LevelA ~= "Missing" & PairTbl.LevelB ~= "Missing", :); end
if isempty(tripleRows), TripleTbl = cell2table(cell(0,8), 'VariableNames', {'BehaviorID','Combo','LevelA','LevelB','LevelC','N','PredictedBehavior','Probability'}); else, TripleTbl = cell2table(tripleRows, 'VariableNames', {'BehaviorID','Combo','LevelA','LevelB','LevelC','N','PredictedBehavior','Probability'}); TripleTbl = TripleTbl(TripleTbl.LevelA ~= "Missing" & TripleTbl.LevelB ~= "Missing" & TripleTbl.LevelC ~= "Missing", :); end
if isempty(quadRows), QuadTbl = cell2table(cell(0,9), 'VariableNames', {'BehaviorID','Combo','LevelA','LevelB','LevelC','LevelD','N','PredictedBehavior','Probability'}); else, QuadTbl = cell2table(quadRows, 'VariableNames', {'BehaviorID','Combo','LevelA','LevelB','LevelC','LevelD','N','PredictedBehavior','Probability'}); QuadTbl = QuadTbl(QuadTbl.LevelA ~= "Missing" & QuadTbl.LevelB ~= "Missing" & QuadTbl.LevelC ~= "Missing" & QuadTbl.LevelD ~= "Missing", :); end
if isempty(quintRows), QuintTbl = cell2table(cell(0,10), 'VariableNames', {'BehaviorID','Combo','LevelA','LevelB','LevelC','LevelD','LevelE','N','PredictedBehavior','Probability'}); else, QuintTbl = cell2table(quintRows, 'VariableNames', {'BehaviorID','Combo','LevelA','LevelB','LevelC','LevelD','LevelE','N','PredictedBehavior','Probability'}); QuintTbl = QuintTbl(QuintTbl.LevelA ~= "Missing" & QuintTbl.LevelB ~= "Missing" & QuintTbl.LevelC ~= "Missing" & QuintTbl.LevelD ~= "Missing" & QuintTbl.LevelE ~= "Missing", :); end

%% ===================== 9) VERBOSE REPORT (CONSOLE) =====================
fprintf("\n================ DEMOGRAPHICS DRIVING LEVEL 4 OR 5 (COMBINED PROB >= %.2f) ================\n", minProbReport);
for j=1:m
    Bj = behaviorID(j); bHead = behaviorHeader(j);
    fprintf('\n%s | %s\n', Bj, bHead);
    foundPattern = false;
    
    if ~isempty(SingleTbl), rows = sortrows(SingleTbl(SingleTbl.BehaviorID == Bj, :), "Probability", "descend"); if height(rows)>0, foundPattern = true; for r=1:height(rows), fprintf('- [1-Way Single]   %s = %-15s | N=%-4d -> Predicts Level 4 or 5 with %.1f%% prob\n', rows.Feature(r), rows.Level(r), rows.N(r), rows.Probability(r)*100); end; end; end
    if ~isempty(PairTbl), rows = sortrows(PairTbl(PairTbl.BehaviorID == Bj, :), "Probability", "descend"); if height(rows)>0, foundPattern = true; for r=1:height(rows), fprintf('- [2-Way Joint]    %s = (%s, %s) | N=%-4d -> Predicts Level 4 or 5 with %.1f%% prob\n', rows.Combo(r), rows.LevelA(r), rows.LevelB(r), rows.N(r), rows.Probability(r)*100); end; end; end
    if ~isempty(TripleTbl), rows = sortrows(TripleTbl(TripleTbl.BehaviorID == Bj, :), "Probability", "descend"); if height(rows)>0, foundPattern = true; for r=1:height(rows), fprintf('- [3-Way Joint]    %s = (%s, %s, %s) | N=%-4d -> Predicts Level 4 or 5 with %.1f%% prob\n', rows.Combo(r), rows.LevelA(r), rows.LevelB(r), rows.LevelC(r), rows.N(r), rows.Probability(r)*100); end; end; end
    if ~isempty(QuadTbl), rows = sortrows(QuadTbl(QuadTbl.BehaviorID == Bj, :), "Probability", "descend"); if height(rows)>0, foundPattern = true; for r=1:height(rows), fprintf('- [4-Way Joint]    %s = (%s, %s, %s, %s) | N=%-4d -> Predicts Level 4 or 5 with %.1f%% prob\n', rows.Combo(r), rows.LevelA(r), rows.LevelB(r), rows.LevelC(r), rows.LevelD(r), rows.N(r), rows.Probability(r)*100); end; end; end
    if ~isempty(QuintTbl), rows = sortrows(QuintTbl(QuintTbl.BehaviorID == Bj, :), "Probability", "descend"); if height(rows)>0, foundPattern = true; for r=1:height(rows), fprintf('- [5-Way Joint]    %s = (%s, %s, %s, %s, %s) | N=%-4d -> Predicts Level 4 or 5 with %.1f%% prob\n', rows.Combo(r), rows.LevelA(r), rows.LevelB(r), rows.LevelC(r), rows.LevelD(r), rows.LevelE(r), rows.N(r), rows.Probability(r)*100); end; end; end
    
    if ~foundPattern
        fprintf('  (No combinations predict Level 4 or 5 combined at %.0f%% probability)\n', minProbReport*100);
    end
end
fprintf("\nDONE.\n");

%% ===================== 10) GENERATE FIGURES =====================
figure('Name', 'Model Generalization (Train vs Test +/- 1 Accuracy)', 'Color', 'w', 'Position', [100 100 900 400]);
barData = [acc_tr_pm1(:)*100, acc_te_pm1(:)*100];
b = bar(barData, 'grouped');
b(1).FaceColor = [0.2 0.6 0.8]; b(2).FaceColor = [0.8 0.3 0.3];
set(gca, 'XTick', 1:m, 'XTickLabel', behaviorID);
ylabel('Accuracy +/- 1 Level (%)'); title('Training vs. Test Accuracy (+/- 1 Level)');
legend('Train Accuracy', 'Test Accuracy', 'Location', 'best'); grid on;

valid_te = ~isnan(Y(teIdx,1)); 
if any(valid_te)
    [~, cls_te] = max(pTe_s2(valid_te,:,1), [], 2);
    true_labels = Y(teIdx(valid_te), 1);
    figure('Name', 'Confusion Matrix: Behavior 1', 'Color', 'w');
    confusionchart(true_labels, cls_te, 'Title', '5-Class Confusion Matrix (B1 Test Set)', ...
        'RowSummary','row-normalized', 'ColumnSummary','column-normalized');
end

%% =========================== LOCAL FUNCTIONS ==========================
function idx = excelColToIndex(s)
    s = upper(char(s)); idx = 0; for i=1:length(s), idx = idx*26 + (s(i)-'A'+1); end
end
function idx = resolveColumnIndex(vars, orig, pat)
    idx = find(contains(lower(vars), lower(pat)) | contains(lower(orig), lower(pat)));
end
function idx = pickAcademicPositionColumn(vars, orig)
    cands = resolveColumnIndex(vars, orig, "academic position");
    if isempty(cands), cands = resolveColumnIndex(vars, orig, "targets' positi"); end
    if isempty(cands), cands = resolveColumnIndex(vars, orig, "position"); end
    idx = cands(1);
end
function num = parseNumeric(raw), num = str2double(string(raw)); end
function [catOut, info] = makeAgeBins(num, numBins), catOut = categorical(discretize(num, numBins)); info = table(); end
function [X, names] = oneHotFromCategorical(C, name), cats = categories(C); X = dummyvar(C); names = name + "_" + string(cats); end
function [Xint, names] = buildSelectedInteractions(~, ~, ~, ~, ~, ~, ~, ~, ~, ~, ~), Xint = []; names = strings(0,1); end
function [X, names] = dropZeroVarianceCols(X, names), v = var(X, 0, 1, 'omitnan'); keep = v > 0; X = X(:, keep); names = names(keep); end
function y = encodeLikert5(raw)
    s = lower(strtrim(string(raw))); y = nan(size(s));
    y(contains(s, "never")) = 1; y(contains(s, "occasionally")) = 2;
    y(contains(s, "moderately")) = 3; y(contains(s, "often")) = 4; y(contains(s, "always")) = 5;
end
function t = makeTreeTemplate(maxSplits, minLeaf)
    maxSplits = max(0, round(double(maxSplits))); minLeaf = max(1, round(double(minLeaf)));
    try, t = templateTree('MaxNumSplits', maxSplits, 'MinLeafSize', minLeaf); return; catch, end
    t = templateTree('MaxSplits', maxSplits, 'MinLeafSize', minLeaf);
end