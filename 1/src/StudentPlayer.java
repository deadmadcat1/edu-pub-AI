import java.util.ArrayList;

import static java.lang.Math.max;
import static java.lang.Math.min;

public class StudentPlayer extends Player{
    public StudentPlayer(int playerIndex, int[] boardSize, int nToConnect) {
        super(playerIndex, boardSize, nToConnect);
    }

    private int updateStateValue(int currentPlayer, int i){
        int incentive = 2;
        return currentPlayer == this.playerIndex ? i * incentive : -i;
    }

    private int[] evaluateBoardState(Board board){
        int stateValue = 0;
        int [] returnValueWithDummyStep = new int[2]; //just to be compatible with minimax passing steps and vals
        returnValueWithDummyStep[0] = -1;
        int winner = board.getWinner();
        if (winner < 0) {
            int[][] state = board.getState();
            int col = board.getLastPlayerColumn();
            int row = board.getLastPlayerRow();
            int currentPlayer = board.getLastPlayerIndex();
            for(int i = 2; i < nToConnect; i++) {
                //check row
                int nInARow = 0;

                int startCol = max(0, col - i + 1);
                int endCol = min(boardSize[1], col + i);

                for(int c = startCol; c < endCol; c++) {
                    if(state[row][c] == currentPlayer) {
                        nInARow++;
                        if(nInARow == i) {
                            stateValue += updateStateValue(currentPlayer, i);
                            break;
                        }
                    } else
                        nInARow = 0;
                }
                //check column
                int nInACol = 0;

                int startRow = max(0, row - i + 1);
                int endRow = min(boardSize[0], row + i);

                for(int r = startRow; r < endRow; r++) {
                    if(state[r][col] == currentPlayer) {
                        nInACol++;
                        if(nInACol == i) {
                            stateValue += updateStateValue(currentPlayer, i);
                            break;
                        }
                    } else
                        nInACol = 0;
                }
                //check primary diagonal
                int nInADiagonal = 0;

                int stepLeftUp = min(i - 1, min(row, col));
                int stepRightDown = min(i, min(boardSize[0] - row, boardSize[1] - col));

                if ((stepLeftUp + stepRightDown) >= i) {
                    for(int diagonalStep = -stepLeftUp; diagonalStep < stepRightDown; diagonalStep++) {
                        if(state[row + diagonalStep][col + diagonalStep] == this.playerIndex) {
                            nInADiagonal++;
                            if(nInADiagonal == i) {
                                stateValue += updateStateValue(currentPlayer, i);
                                break;
                            }
                        } else {
                            nInADiagonal = 0;
                        }
                    }
                }
                //check secondary diagonal
                int nInASkewDiagonal = 0;

                int stepLeftDown = min(i - 1, min(boardSize[0] - row - 1, col));
                int stepRightUp = min(i, min(row + 1, boardSize[1] - col));

                if ((stepRightUp + stepLeftDown) >= i) {
                    for(int skewDiagonalStep = -stepLeftDown; skewDiagonalStep < stepRightUp; skewDiagonalStep++) {
                        if(state[row - skewDiagonalStep][col + skewDiagonalStep] == this.playerIndex) {
                            nInASkewDiagonal++;
                            if(nInASkewDiagonal == i) {
                                stateValue += updateStateValue(currentPlayer, i);
                                break;
                            }
                        } else
                            nInASkewDiagonal = 0;
                    }
                }
            }// end loop
            returnValueWithDummyStep[1] = stateValue;
            return returnValueWithDummyStep;
        }// /no winner

        if(winner == this.playerIndex) {    //victory
            stateValue = Integer.MAX_VALUE;
        } else if(winner == 0) {     //draw
            stateValue = -17;
        } else {                      //defeat
            stateValue = -18;
        }
        returnValueWithDummyStep[1] = stateValue;
        return returnValueWithDummyStep;
    }

    private int[] minimax(Board board, int depth, int opponent){
        if (board.gameEnded() || depth <= 0){
            return evaluateBoardState(board);
        }

        int prevPlayer = board.getLastPlayerIndex();
        if (prevPlayer == opponent) {
            int[] stepWithMaxValue = {-1,Integer.MIN_VALUE};
            int[] val;
            ArrayList<Integer> validSteps = board.getValidSteps();
            for(int step: validSteps) {
                Board workingCopy = new Board(board);
                workingCopy.step(this.playerIndex, step);
                val = minimax(workingCopy, depth-1, opponent);
                if (val[1] > stepWithMaxValue[1]){
                    stepWithMaxValue = val;
                    stepWithMaxValue[0] = step; //instead of passing step every rec.level
                }
            }
            return stepWithMaxValue;
        }else{
            int[] stepWithMinValue = {-1, Integer.MAX_VALUE};
            int[] val;
            ArrayList<Integer> validSteps = board.getValidSteps();
            for(int step: validSteps) {
                Board workingCopy = new Board(board);
                workingCopy.step(opponent, step);
                val = minimax(workingCopy, depth-1, opponent);
                if (val[1] < stepWithMinValue[1]){
                    stepWithMinValue = val;
                    stepWithMinValue[0] = step; //instead of passing step every rec.level
                }
            }
            return stepWithMinValue;
        }
    }

    @Override
    public int step(Board board) {
        int recursionDepth = 4;
        return minimax(board, recursionDepth, board.getLastPlayerIndex())[0];
    }
}