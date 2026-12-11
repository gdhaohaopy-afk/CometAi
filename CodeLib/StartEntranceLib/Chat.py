from CodeLib.CommonLib.ConstantsLib.Identifier import Identifier
from CodeLib.ModuleLib.CharsModuleLib.CharsTabModule import CharsTab
from CodeLib.ModuleLib.TransformerModuleLib.TransformerModuleGather import Transformer
from CodeLib.ModuleLib.TransformerModuleLib.InnerOpLib.CupyOp import Cupy

import numpy as np
import cupy as cp

"""
需经过训练方可开启对话，否则
无缓存文件会导致报错
"""


class Chat:
    _EXIT: str = "exit"

    _INPUT_MAXIMUM: int = 128
    _ANSWER_MAXIMUM: int = 128

    _PUNISH_NUM: float = 3
    _TOP_NUM: int = 6
    _GREED_NUM: float = 0.8

    _LINE_MAXIMUM: int = 16

    _HISTORY_MAXIMUM: int = 256

    _AI_NAME: str = "Comet"

    def __init__(self):
        self._chars_tab: CharsTab = CharsTab(open_print_chars_tab_information=False)
        self._chars_type_list = self._chars_tab.chars_type_list
        self._chars_index = self._chars_tab.chars_index
        self._index_chars = self._chars_tab.index_chars

        self._transformer: Transformer = Transformer(is_train=False)

        self._cupy: Cupy = Cupy()

        self._history: list[str] = []

        self._run()

    def _handle_exit(self, user_input: str):
        if user_input == self._EXIT:
            print('感谢使用')
            exit()

    def _filter_user_input(self, user_input: str) -> str:
        return "".join([word for word in user_input if word in self._chars_type_list])

    def _conversion_idx(self, user_input: str) -> np.ndarray:
        return np.array([self._chars_index[word] for word in user_input], dtype=np.int32)

    def _create_answer(self, user_input: list[str]) -> list[str]:
        model_input = self._history + [Identifier.QUESTION] + user_input + [Identifier.ANSWER]

        answer = []
        created_chars_idx_list = []

        print(f'{self._AI_NAME}:', end="")

        while len(answer) < self._ANSWER_MAXIMUM and model_input[-1] != Identifier.END:
            predict = \
                self._transformer.forward(input_idx=self._conversion_idx(model_input)[None, :], return_predict=True)[
                    0, -1, :].astype(cp.float32)

            for idx in created_chars_idx_list:
                predict[idx] /= self._PUNISH_NUM
            predict /= predict.sum()

            zeros_like_predict = self._cupy.zeros_like(predict, dtype=cp.float32)
            top_idx = cp.argsort(predict)[-self._TOP_NUM:]
            zeros_like_predict[top_idx] = predict[top_idx]
            predict = zeros_like_predict
            predict /= predict.sum()

            if predict.max() >= self._GREED_NUM:
                predict_idx = cp.argmax(predict)
            else:
                predict_idx = cp.random.choice(predict.shape[0], size=1, p=predict)

            predict_idx = predict_idx.item()
            created_chars_idx_list.append(predict_idx)
            predict_word = self._index_chars[predict_idx]
            answer.append(predict_word)
            model_input.append(predict_word)

            print(predict_word, end="\n" if len(answer) % self._LINE_MAXIMUM == 0 else "")

        return answer[:-1]

    def _update_history(self, user_input: list[str], answer: list[str]):
        self._history = self._history + [Identifier.QUESTION] + user_input + [Identifier.ANSWER] + answer + [
            Identifier.END]
        self._history = self._history[-self._HISTORY_MAXIMUM:]

    def _run(self):
        while True:
            user_input = self._filter_user_input(input(f"用户({self._EXIT}退出):"))
            if not user_input or self._INPUT_MAXIMUM < len(user_input):
                print('无效输入')
                continue

            self._handle_exit(user_input)
            list_user_input = list(user_input)
            answer = self._create_answer(list_user_input)
            self._update_history(list_user_input, answer)


if __name__ == '__main__':
    Chat()
