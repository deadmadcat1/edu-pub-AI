import numpy as np  # (működik a Moodle-ben is)


######################## 1. feladat, entrópiaszámítás #########################
def get_entropy(n_cat1: int, n_cat2: int) -> float:
    entropy = 0
    if n_cat1 <= 0 or n_cat2 <= 0:
        return entropy

    total = n_cat1 + n_cat2

    cat1_prob = n_cat1 / total
    cat2_prob = n_cat2 / total

    entropy = -(cat1_prob * np.log2(cat1_prob) + cat2_prob * np.log2(cat2_prob))
    return entropy

###################### 2. feladat, optimális szeparáció #######################
def get_best_separation(features: np.ndarray,
                        labels: np.ndarray) -> (int, int):
    best_separation_feature, best_separation_value = 0, 0

    base_entropy = get_entropy(*np.bincount(labels,minlength=2))

    for i in range(len(features[0])):
        for record in features:
            left_subset = labels[features[:, i] <= record[i]]
            right_subset = labels[features[:, i] > record[i]]
            separation = calculate_separation(left_subset, right_subset)
            if separation < base_entropy:
                base_entropy = separation
                best_separation_value = record[i]
                best_separation_feature = i
    return best_separation_feature, best_separation_value


def calculate_separation(e, f):
    left_size = e.shape[0]
    right_size = f.shape[0]
    total_size = left_size + right_size

    left_ratio = left_size / total_size
    right_ratio = right_size / total_size

    separation = left_ratio * get_entropy(*np.bincount(e, minlength=2)) + right_ratio * get_entropy(*np.bincount(f,minlength=2))
    return separation

################### 3. feladat, döntési fa implementációja ####################
def main():
    features = []
    labels = []
    file = open("train.csv", "r")
    if file:
        for line in file:
            vals = [int(item) for item in line.rstrip('\n').split(',')]
            features.append(vals[:-1])
            labels.append(vals[-1])
        file.close()

    features = np.array(features)
    labels = np.array(labels)

    decisiontree = buildtree(features, labels)

    file = open("test.csv", "r")
    if file:
        outfile = open("results.csv", "w")
        for line in file:
            vals = [int(item) for item in line.rstrip('\n').split(',')]
            vals = np.array(vals)
            current_node = decisiontree
            while isinstance(current_node, dict):
                if vals[current_node.get("feature")] <= current_node.get("value"):
                    current_node = current_node.get("left")
                else:
                    current_node = current_node.get("right")

            outfile.write(f"{current_node}\n")
        file.close()
        outfile.close()
    return 0

def buildtree(features, labels):
    if 0 == get_entropy(*np.bincount(labels, minlength=2)):
        return labels[0]
    else:
        bestseparation = get_best_separation(features,labels)
        this = {"feature":bestseparation[0]
                ,"value":bestseparation[1]}

        this["left"] = buildtree(features[features[:, this.get("feature")] <= this.get("value")]
                                 ,labels[features[:, this.get("feature")] <= this.get("value")])
        this["right"] = buildtree(features[features[:, this.get("feature")] > this.get("value")]
                                  ,labels[features[:, this.get("feature")] > this.get("value")])
        return this



if __name__ == "__main__":
    main()