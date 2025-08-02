import numpy as np
from scipy.optimize import linear_sum_assignment as hungarian

class IHOPattacker:
    """
    IHOP+ attack implementation for keyword prediction based on the IHOP paper.
    """
    
    def __init__(self, F_real, F_sim, M_real, M_sim, n_query_multi, n_doc_multi, n_iters=100, p_free=0.5, is_fvp=False):

        self.n_iters = n_iters
        self.p_free = p_free
        self.F_real = F_real
        self.F_sim = F_sim
        self.M_real = M_real
        self.M_sim = M_sim
        self.n_windows = len(self.M_real)
        self.n_timeslots = len(self.F_real[0])

        if is_fvp==False:
            for i in range(self.n_timeslots):
                self.F_sim[:, i] = self.F_sim[:,i]/np.sum(self.F_sim[:,i])
                self.F_real[:, i] = self.F_real[:,i]/np.sum(self.F_real[:,i])
        else:
            for i in range(self.n_timeslots):
                self.F_sim[:, i] = self.F_sim[:,i]/np.mean(self.F_sim[:,i])
                self.F_real[:, i] = self.F_real[:,i]/np.mean(self.F_real[:,i])

        for i in range(self.n_windows):
            min_non_zero = np.min(self.M_sim[i][self.M_sim[i] > 0])/10000
            self.M_sim[i][self.M_sim[i] == 0] = min_non_zero
        for i in range(self.n_windows):
            min_non_zero = np.min(self.M_real[i][self.M_real[i] > 0])/10000
            self.M_real[i][self.M_real[i] == 0] = min_non_zero


        self.n_toks = len(self.F_real)
        self.n_kws = len(self.F_sim)
        self.n_query_multi = n_query_multi
        print("n_toks:", self.n_toks, "n_kws:", self.n_kws, "n_windows:", self.n_windows)
        self.n_doc_multi = n_doc_multi

    def attack(self):
        ground_truth_toks = []
        ground_truth_kws = []
        unknown_toks = [i for i in range(self.n_toks) if i not in ground_truth_toks]
        unknown_kws = [i for i in range(self.n_kws) if i not in ground_truth_kws]

        c_matrix_original = self.compute_coef_matrix(unknown_kws, unknown_toks, ground_truth_kws, ground_truth_toks)
        print("c_matrix_original", c_matrix_original.shape)
        try:
            row_ind, col_ind = hungarian(c_matrix_original)
        except ValueError as ve:
            print(ve)
            print(c_matrix_original)
        

        keyword_predictions_for_each_token = {}
        for j, i in zip(col_ind, row_ind):
            keyword_predictions_for_each_token[unknown_toks[j]] = unknown_kws[i]
        n_free = int(self.p_free * len(unknown_toks))

        for k in range(self.n_iters):
            random_unknown_tokens = list(np.random.permutation(unknown_toks))
            free_tokens = random_unknown_tokens[:n_free]
            fixed_tokens = random_unknown_tokens[n_free:] + ground_truth_toks
            fixed_keywords = [keyword_predictions_for_each_token[int(token)] for token in fixed_tokens]
            free_keywords = [rep for rep in unknown_kws if rep not in fixed_keywords]

            c_matrix = self.compute_coef_matrix(free_keywords, free_tokens, fixed_keywords, fixed_tokens)

            row_ind, col_ind = hungarian(c_matrix)
            
            for j, i in zip(col_ind, row_ind):
                keyword_predictions_for_each_token[free_tokens[j]] = free_keywords[i]
        return keyword_predictions_for_each_token
    

    def compute_coef_matrix(self, free_keywords, free_tags, fixed_keywords, fixed_tags):
        # co-oc
        cost_Vol = self._build_cost_Vol_some_fixed(0, free_keywords, free_tags, fixed_keywords, fixed_tags)
        for t in range(1, self.n_windows):
            cost_Vol += self._build_cost_Vol_some_fixed(t, free_keywords, free_tags, fixed_keywords, fixed_tags)

        # frequency
        cost_freq = self._build_cost_freq_some_fixed(0, free_keywords, free_tags, fixed_keywords, fixed_tags)
        for t in range(1, self.n_timeslots):
            cost_freq += self._build_cost_freq_some_fixed(t, free_keywords, free_tags, fixed_keywords, fixed_tags)
        return cost_Vol + cost_freq

    def _build_cost_Vol_some_fixed(self, t, free_keywords, free_tags, fixed_keywords, fixed_tags):
        cost_vol = -self.compute_log_binomial_probability_matrix(self.n_doc_multi[t], np.diagonal(self.M_sim[t])[free_keywords], np.diagonal(self.M_real[t])[free_tags] * self.n_doc_multi[t])
        for tag, kw in zip(fixed_tags, fixed_keywords):
            cost_vol -= self.compute_log_binomial_probability_matrix(self.n_doc_multi[t], self.M_sim[t][kw, free_keywords], self.M_real[t][tag, free_tags] * self.n_doc_multi[t])
        return cost_vol
    
    def _build_cost_freq_some_fixed(self, t, free_keywords, free_tags, fixed_keywords, fixed_tags):
        tmp = np.array([self.F_sim[free_keywords, t]]).T
        tmp[tmp == 0] = 1e-30  # To avoid numerical errors.
        cost_freq = - (self.n_query_multi[t] * self.F_real[free_tags, t]) * np.log(tmp)
        return cost_freq

    def compute_log_binomial_probability_matrix(self, n_docs, probabilities, observations):
        probabilities = np.array(probabilities)
        if any(probabilities > 0):
            probabilities[probabilities == 0] = min(probabilities[probabilities > 0]) / 100  # To avoid numerical errors. An error would mean the adversary information is very off.
        else:
            probabilities += 1e-30
        tmp = 1 - np.array(probabilities)
        tmp[tmp == 0] = 1e-30
        column_term = np.array([np.log(probabilities) - np.log(tmp)]).T
        last_term = np.array([n_docs * np.log(tmp)]).T
        log_matrix = np.array(observations) * column_term + last_term
        return log_matrix