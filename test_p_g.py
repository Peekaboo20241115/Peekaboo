from run_single_attack_5 import run_single_attack
import os
import pickle
import tqdm
import sys
def test_p_g(p_g, is_fvp, dataset, test_times):
    # print(Cycles_number,is_fvp,dataset,test_times) 
    if not os.path.exists("./results"):
        os.mkdir("./results")
    if not os.path.exists("./results/p_g"):
        os.mkdir("./results/p_g")
    # save_dir = "./results/similar_dataset_percent"
    Cycles_number = [5]
    print("test_p_g","Cycles_number:", Cycles_number, "is_fvp:", is_fvp, "dataset:", dataset, "test_times:", test_times, "p_g:", p_g)
    for cycles_number in Cycles_number:
        leakage_params={}
        leakage_params["cycles_number"] = cycles_number
        leakage_params["observed_timeslot_number_per_cycle"]=[1]*leakage_params["cycles_number"]
        leakage_params["unobserved_timeslot_num_per_cycle"]=[9]*leakage_params["cycles_number"]
        leakage_params["observed_query_number_per_timeslot"]=10000
        leakage_params["is_fvp"]=is_fvp
        leakage_params["attack_similar_dataset_percent"] = 0.5

        dataset_params = {}
        dataset_params["dataset_name"]=dataset
        dataset_params["deleted_email_percent"]=0.1
        if dataset == "lucene":
            dataset_params["storage_time_limit"]=365 * 3
        elif dataset == 'enron':
            dataset_params["storage_time_limit"]=365
        elif dataset == "wikipedia":
            dataset_params["storage_time_limit"]=180
        dataset_params["kws_universe_size"]=500
        dataset_params["kws_extraction"]="sorted"

###################Jigsaw+################
        Acc = []
        for _ in tqdm.tqdm(range(test_times)):
            attack_params = {}
            attack_params["attack_name"]="Jigsaw+"
            attack_params["need_deduce_sp"]=True
            attack_params["need_cooccurrence"]=True
            attack_params["is_truth"] = False
            attack_params["alpha"]= 0.5
            attack_params["beta"]= 0.9
            if is_fvp == True:
                attack_params["BaseRec"] = 15
                attack_params["ConfRec"] = 5
            deduce_sp_params={}
            deduce_sp_params["delta"]=0.95
            deduce_sp_params["p_q_threshold"]=p_g
            deduce_sp_params["layer_match"] = 5
            attack_params["deduce_sp_params"]=deduce_sp_params
            acc,ari = run_single_attack(leakage_params,dataset_params,attack_params)
            print("Jigsaw+, cycle_number:",cycles_number," Acc:",acc," Ari:",ari)
            Acc.append(acc)
        with open("./results/p_g/Jigsaw_plus_"+dataset+"_is_fvp_"+str(int(is_fvp))+"_p_g_"+str(p_g)+".pkl","wb") as f:
            pickle.dump(Acc,f)
##################Sap+#######################
        Acc = []
        for _ in tqdm.tqdm(range(test_times)):
            attack_params = {}
            attack_params["attack_name"]="SAP+"
            attack_params["need_deduce_sp"]=True
            attack_params["need_cooccurrence"]=False
            attack_params["is_truth"] = False
            attack_params["alpha"]= 0.5
           
            deduce_sp_params={}
            deduce_sp_params["delta"]=0.95
            deduce_sp_params["p_q_threshold"]=p_g
            deduce_sp_params["layer_match"] = 5
            attack_params["deduce_sp_params"]=deduce_sp_params
            acc,ari = run_single_attack(leakage_params,dataset_params,attack_params)
            print("SAP+, cycle_number:",cycles_number," Acc:",acc," Ari:",ari)
            Acc.append(acc)
        with open("./results/p_g/SAP_plus_"+dataset+"_is_fvp_"+str(int(is_fvp))+"_p_g_"+str(p_g)+".pkl","wb") as f:
            pickle.dump(Acc,f)
#################################FMA############
        # Acc = []
        # for _ in tqdm.tqdm(range(test_times)):
        #     attack_params = {}
        #     attack_params["attack_name"]="FMA"
        #     attack_params["delta"] = 0.95
        #     attack_params["need_deduce_sp"]=False
        #     attack_params["need_cooccurrence"]=False
        #     attack_params["is_truth"] = False
        #     deduce_sp_params={}
        #     deduce_sp_params["delta"]=0.95
        #     attack_params["deduce_sp_params"]=deduce_sp_params
        #     acc,ari = run_single_attack(leakage_params,dataset_params,attack_params)
        #     print("FMA, cycle_number:",cycles_number," Acc:",acc," Ari:",ari)
        #     Acc.append(acc)
        # with open("./results/comparison/FMA_"+dataset+"_is_fvp_"+str(int(is_fvp))+"_cycles_numer_"+str(cycles_number)+".pkl","wb") as f:
        #     pickle.dump(Acc,f)
########################SP&Jigsaw+############
        # Acc = []
        # for _ in tqdm.tqdm(range(test_times)):
        #     attack_params = {}
        #     attack_params["attack_name"]="Jigsaw+"
        #     attack_params["need_deduce_sp"]=True
        #     attack_params["need_cooccurrence"]=True
        #     attack_params["is_truth"] = True
        #     attack_params["alpha"]= 0.5
        #     attack_params["beta"]= 0.9
        #     if is_fvp == True:
        #         attack_params["BaseRec"] = 15
        #         attack_params["ConfRec"] = 5
        #     deduce_sp_params={}
        #     deduce_sp_params["delta"]=0.95
        #     deduce_sp_params["p_q_threshold"]=p_g
        #     deduce_sp_params["layer_match"] = 5
        #     attack_params["deduce_sp_params"]=deduce_sp_params
        #     acc,ari = run_single_attack(leakage_params,dataset_params,attack_params)
        #     print("SP&Jigsaw+, cycle_number:",cycles_number," Acc:",acc," Ari:",ari)
        #     Acc.append(acc)
        # with open("./results/p_g/SPJigsaw_plus_"+dataset+"_is_fvp_"+str(int(is_fvp))+"_p_g_"+str(p_g)+".pkl","wb") as f:
        #     pickle.dump(Acc,f)
###################SP&SAP+######################
        # Acc = []
        # for _ in tqdm.tqdm(range(test_times)):
        #     attack_params = {}
        #     attack_params["attack_name"]="SAP+"
        #     attack_params["need_deduce_sp"]=True
        #     attack_params["need_cooccurrence"]=False
        #     attack_params["is_truth"] = True
        #     attack_params["alpha"]= 0.5
           
        #     deduce_sp_params={}
        #     deduce_sp_params["delta"]=0.95
        #     deduce_sp_params["p_q_threshold"]=p_g
        #     deduce_sp_params["layer_match"] = 5
        #     attack_params["deduce_sp_params"]=deduce_sp_params
        #     acc,ari = run_single_attack(leakage_params,dataset_params,attack_params)
        #     print("SPSAP+, cycle_number:",cycles_number," Acc:",acc," Ari:",ari)
        #     Acc.append(acc)
        # with open("./results/p_g/SPSAP_plus_"+dataset+"_is_fvp_"+str(int(is_fvp))+"_p_g_"+str(p_g)+".pkl","wb") as f:
        #     pickle.dump(Acc,f)

##################IHOP+######################
        # Acc = []
        # for _ in tqdm.tqdm(range(test_times)):
        #     attack_params = {}
        #     attack_params["attack_name"]="IHOP+"
        #     attack_params["need_deduce_sp"]=True
        #     attack_params["need_cooccurrence"]=True
        #     attack_params["is_truth"] = False
        #     attack_params["n_iters"]= 500
        #     attack_params["p_free"]= 0.5
        #     # if is_fvp == True:
        #         # attack_params["BaseRec"] = 15
        #         # attack_params["ConfRec"] = 5
        #     deduce_sp_params={}
        #     deduce_sp_params["delta"]=0.95
        #     deduce_sp_params["p_q_threshold"]=p_g
        #     deduce_sp_params["layer_match"] = 5
        #     attack_params["deduce_sp_params"]=deduce_sp_params
        #     acc,ari = run_single_attack(leakage_params,dataset_params,attack_params)
        #     print("IHOP+, cycle_number:",cycles_number," Acc:",acc," Ari:",ari)
        #     Acc.append(acc)
        # with open("./results/p_g/IHOP_plus_"+dataset+"_is_fvp_"+str(int(is_fvp))+"_p_g_"+str(p_g)+".pkl","wb") as f:
        #     pickle.dump(Acc,f)

if __name__ == '__main__':

    # cycles_num = [5]
    is_fvp = True
    datasets = ['wikipedia', 'lucene']
    p_gs = [0.05, 0.1, 0.2, 0.4]
    for dataset in datasets:
        for p_g in p_gs:
            test_p_g(p_g, is_fvp, dataset, 1)
