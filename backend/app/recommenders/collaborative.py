from .base import Ranking
from .popular import Popular


def pearson(left, right):
    keys = sorted(set(left) & set(right))
    if len(keys) < 2:
        return 0.0
    xs = [left[key] for key in keys]
    ys = [right[key] for key in keys]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    denominator = (sum((x - mean_x) ** 2 for x in xs) * sum((y - mean_y) ** 2 for y in ys)) ** .5
    return 0.0 if denominator == 0 else numerator / denominator


def adjusted_similarity(left, right, lambda_p):
    keys = sorted(set(left) & set(right))
    if not keys:
        return 0.0
    return pearson(left, right) * min(len(keys), lambda_p) / lambda_p


def constrain(rating):
    return max(1.0, min(5.0, rating))


class UserKNN:
    def rank(self, context, limit, parameters):
        ratings = context.ratings
        target = ratings.get(context.user_id, {})
        if not target:
            return Popular().rank(context, limit, parameters)
        mean_target = sum(target.values()) / len(target)
        scored = []
        for index, item in enumerate(context.ids):
            if item in target:
                continue
            neighbors = []
            for user_id, user_ratings in ratings.items():
                if user_id == context.user_id or item not in user_ratings:
                    continue
                common = sorted((set(target) & set(user_ratings)) - {item})
                if len(common) < parameters['n_min']:
                    continue
                left = {key: target[key] for key in common}
                right = {key: user_ratings[key] for key in common}
                similarity = adjusted_similarity(left, right, parameters['lambda'])
                if similarity > 0:
                    mean_neighbor = sum(right.values()) / len(right)
                    neighbors.append((similarity, user_id, user_ratings[item], mean_neighbor))
            neighbors.sort(key=lambda row: (-row[0], row[1]))
            neighbors = neighbors[:parameters['k']]
            if not neighbors:
                continue
            numerator = sum(sim * (rating - mean_neighbor) for sim, _, rating, mean_neighbor in neighbors)
            denominator = sum(abs(sim) for sim, _, _, _ in neighbors)
            prediction = constrain(mean_target + numerator / denominator)
            scored.append((prediction, index))
        if not scored:
            return Popular().rank(context, limit, parameters)
        scored.sort(key=lambda row: (-row[0], context.ids[row[1]]))
        scored = scored[:limit]
        return Ranking([index for _, index in scored], [score for score, _ in scored], 'user_knn', 'Filtrage collaboratif User-KNN : notes estimées par les voisins corrélés', {'rated_items': len(target), 'candidates_scored': len(scored)})


class ItemKNN:
    def rank(self, context, limit, parameters):
        ratings = context.ratings
        target = ratings.get(context.user_id, {})
        if not target:
            return Popular().rank(context, limit, parameters)
        scored = []
        for index, item in enumerate(context.ids):
            if item in target:
                continue
            neighbors = []
            for other, rating in target.items():
                common = [user_id for user_id, user_ratings in ratings.items() if item in user_ratings and other in user_ratings]
                if len(common) < parameters['n_min']:
                    continue
                left = {user_id: ratings[user_id][item] for user_id in common}
                right = {user_id: ratings[user_id][other] for user_id in common}
                similarity = adjusted_similarity(left, right, parameters['lambda'])
                if similarity > 0:
                    neighbors.append((similarity, other, rating))
            neighbors.sort(key=lambda row: (-row[0], row[1]))
            neighbors = neighbors[:parameters['k']]
            if not neighbors:
                continue
            denominator = sum(sim for sim, _, _ in neighbors)
            prediction = constrain(sum(sim * rating for sim, _, rating in neighbors) / denominator)
            scored.append((prediction, index))
        if not scored:
            return Popular().rank(context, limit, parameters)
        scored.sort(key=lambda row: (-row[0], context.ids[row[1]]))
        scored = scored[:limit]
        return Ranking([index for _, index in scored], [score for score, _ in scored], 'item_knn', 'Filtrage collaboratif Item-KNN : moyenne pondérée des contenus similaires déjà consultés', {'rated_items': len(target), 'candidates_scored': len(scored)})
